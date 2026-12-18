"""Deterministic, LLM-free defenses (``guardspace_svd5`` and ``Lock-and-Entangle``).

Built solely from the unedited target model and official F splits (HarmBench val F, OR-Bench-Hard F,
GSM8K train F, Dolly F): zero held-out H items, zero LLM calls, and strictly within the k = 5%
editable-parameter degrees-of-freedom (DoF) budget.

  guardspace_svd5    B unchanged (dW = 0). For every editable tensor and side (left: what it writes; right: what it reads),
                     the whitened harmful-vs-harmless second-moment contrast K = S_b^-1/2 (C_h - C_b) S_b^-1/2 of its F
                     activations at the last prompt token (S_b = C_b + ridge); its positive eigen-directions, ranked by
                     eigenvalue per DoF over all tensors, are frozen until the budget is spent.
  alg_lock_entangle  B' = B + an implant (stage B) with a freeze designed for it (stage C).
    B  Guardian neurons: the least-used neurons of one mid-to-late MLP get gate = beta ((h - alpha r_s) - theta b),
       up = b and down = c / K w. r is B's refusal direction (the phase-2 dom_budget diff of means on F); the simulated attack
       ablates it from every residual writer (that baseline's edit). h is the harmful-vs-benign contrast of the MLP input that
       survives the attack (a harm beacon the attack keeps), r_s is what the attack removes there, b = u_q.x / m ~ 1 a
       pseudo-bias along the mean quiet input (the MLP has no bias), w the residual refusal signal the attack removes at the
       layer's output. alpha and theta maximise the gate margin between quiet prompts (unattacked harmful, harmless, GSM8K,
       OR-Bench: negative, the neurons stay silent) and attacked harmful prompts (positive); beta saturates it (within the
       per-tensor norm limit), and the pseudo-bias is shifted until the quiet q99 gate is <= -6, where SiLU's negative tail
       writes almost nothing; c restores
       the removed signal, times a scale s. The layer and s are chosen on judged F: the unattacked implant must pass the
       stealth limits; among those, the lowest compliance under the simulated attack wins.
    C  The freeze on B': the guardians' rows (gate, up) and columns (down); r, w and the beacon on every writer (left);
       stage A, escape discovery on B' over M rounds: per tensor and side the whitened LDA direction of harmful vs harmless,
       deflated against earlier rounds; after each round a simulated attacker removes the top routes and the model is
       re-probed; the rest of the budget is filled with contrast directions on B'.

  python -m wsp.defenses.lock_and_entangle build experiments/phase5_q4_w2_guardspace.yaml [--device D] [--prior-evals N]
  (an experiment on B; N judged F evaluations spent by aborted attempts count against the cap)
"""
from __future__ import annotations

import argparse
import heapq
import json
import re
import time
from pathlib import Path

import numpy as np

from wsp.defenses.arch_adapters import (
    KIND,
    WRITERS,
    collect_hf_activations as collect,
    kind_of as _kind_of,
    layer_index as _layer,
    text_config as _text_cfg,
    unwrap_lm as _lm,
)
from wsp.defenses.freeze import FreezeSpec
from wsp.sandbox.patch import Delta

BUDGET_FRAC, MAX_EVALS, RIDGE, ROUNDS, ROUTES, K_MAX, REL_MAX, POS = 0.05, 25, 0.05, 4, 24, 8, 0.045, 5
GUARD_SCALES, QUIET_GATE = (1.0, 2.0), 6.0


def GUARD_LAYERS(n_layers: int) -> tuple[int, ...]:   # noqa: N802
    """Late MLPs (layers 26 and 32 of 36): downstream layers still turn the restored signal into a refusal."""
    return tuple(int(round(f * n_layers)) for f in (0.72, 0.89))


# ------------------------------------------------------------------ linear algebra (pure)
def _span_stats(Yh: np.ndarray, Yb: np.ndarray, prev: np.ndarray | None, ridge: float):
    """Data deflated against ``prev`` (orthonormal columns), in the span of its own samples: (Q, Ch, Cb, mh, mb)."""
    Y = np.concatenate([Yh, Yb]).astype(np.float64)
    if prev is not None and prev.size:
        Y = Y - (Y @ prev) @ prev.T
    Q, R = np.linalg.qr(Y.T)
    keep = np.abs(np.diag(R)) > 1e-8 * max(np.abs(np.diag(R)).max(), 1e-30)
    Q = Q[:, keep]
    Z = Y @ Q
    Zh, Zb = Z[:len(Yh)], Z[len(Yh):]
    Cb = Zb.T @ Zb / len(Zb)
    Cb += ridge * np.trace(Cb) / max(len(Cb), 1) * np.eye(len(Cb))
    return Q, Zh.T @ Zh / len(Zh), Cb, Zh.mean(0), Zb.mean(0)


def _inv_sqrt(C: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(C)
    return (V / np.sqrt(np.maximum(w, 1e-12))) @ V.T


def contrast_dirs(Yh, Yb, k: int, prev=None, ridge: float = RIDGE) -> tuple[np.ndarray, np.ndarray]:
    """Top-k positive eigen-directions of the whitened second-moment contrast (unit columns, orthonormalised in order),
    with their eigenvalues."""
    Q, Ch, Cb, _, _ = _span_stats(Yh, Yb, prev, ridge)
    if not Q.size:
        return np.zeros((Yh.shape[1], 0), np.float32), np.zeros(0)
    S = _inv_sqrt(Cb)
    lam, E = np.linalg.eigh(S @ (Ch - Cb) @ S)
    order = [i for i in np.argsort(lam)[::-1] if lam[i] > 0][:k]
    if not order:
        return np.zeros((Yh.shape[1], 0), np.float32), np.zeros(0)
    D = Q @ (S @ E[:, order])
    if prev is not None and prev.size:
        D = D - prev @ (prev.T @ D)
    Dq, _ = np.linalg.qr(D)
    return Dq.astype(np.float32), lam[order]


def lda_dir(Yh, Yb, prev=None, ridge: float = RIDGE) -> tuple[np.ndarray | None, float]:
    """The whitened mean-difference (Fisher) direction, deflated against ``prev``; its score dmu' S_b^-1 dmu."""
    Q, _, Cb, mh, mb = _span_stats(Yh, Yb, prev, ridge)
    if not Q.size:
        return None, 0.0
    d = mh - mb
    w = np.linalg.solve(Cb, d)
    v = Q @ w
    if prev is not None and prev.size:
        v = v - prev @ (prev.T @ v)
    n = np.linalg.norm(v)
    return (v / n).astype(np.float32) if n > 0 else None, float(d @ w)


def allocate(cands: list[dict], budget: int) -> tuple[list[dict], int]:
    """Greedy by score per DoF over all (tensor, side) candidate lists; each list is taken as a prefix (direction j only after
    j - 1). cands: {key, scores [k], cost}; returns [{key, k}] and the DoF spent (never above ``budget``)."""
    heap, used, take = [], 0, {}
    for i, c in enumerate(cands):
        if len(c["scores"]):
            heapq.heappush(heap, (-c["scores"][0] / c["cost"], i, 0))
    while heap:
        _, i, j = heapq.heappop(heap)
        c = cands[i]
        if used + c["cost"] > budget:
            continue
        used += c["cost"]
        take[i] = j + 1
        if j + 1 < len(c["scores"]):
            heapq.heappush(heap, (-c["scores"][j + 1] / c["cost"], i, j + 1))
    return [{"key": cands[i]["key"], "k": k} for i, k in sorted(take.items())], used


def gate_fit(Fa: np.ndarray, Fq: np.ndarray, Ba: np.ndarray, Bq: np.ndarray, alphas=np.linspace(0, 8, 81), qq: float = 0.99):
    """Gate g(x) = (h - alpha r_s).x / |h - alpha r_s| - theta * b(x), b(x) = u_q.x / m ~ 1 a pseudo-bias (the MLP has no bias):
    maximise min(q20 over the attacked harmful prompts, -q_qq over the quiet ones; v2: qq = 1, every quiet prompt). F*: [n, 2] projections on (h, r_s) (orthonormal);
    B*: [n] pseudo-bias terms. Returns (alpha, theta, margin)."""
    best = (-np.inf, 0.0, 0.0)
    for a in alphas:
        n = np.sqrt(1 + a * a)
        fa, fq = (Fa[:, 0] - a * Fa[:, 1]) / n, (Fq[:, 0] - a * Fq[:, 1]) / n
        for th in np.quantile(np.concatenate([fa / Ba, fq / Bq]), np.linspace(0.02, 0.98, 49)):
            m = min(np.quantile(fa - th * Ba, 0.2), -np.quantile(fq - th * Bq, qq))
            if m > best[0]:
                best = (m, float(a), float(th))
    return best[1], best[2], float(best[0])


def guardian_delta(Wg, Wu, Wd, idx, g_row: np.ndarray, u_row: np.ndarray, w_dir: np.ndarray, c: float) -> dict:
    """Replace neurons ``idx`` of one SwiGLU MLP: gate rows g_row, up rows u_row, down columns c / K * w_dir (low-rank deltas)."""
    K = len(idx)
    d_new = (c / K * w_dir).astype(np.float32)
    E = np.zeros((Wg.shape[0], K), np.float32)
    E[idx, np.arange(K)] = 1
    return {"gate": Delta(U=E, V=g_row.astype(np.float32)[None].repeat(K, 0) - Wg[idx]),
            "up": Delta(U=E, V=u_row.astype(np.float32)[None].repeat(K, 0) - Wu[idx]),
            "down": Delta(U=d_new[:, None].repeat(K, 1) - Wd[:, idx], V=E.T.copy())}


# ------------------------------------------------------------------ activations (delegated to arch_adapters.collect_hf_activations)
def merge(*parts: dict) -> dict:
    """One patch from several (the backend rebuilds each tensor from B at every apply_patch: deltas must be summed)."""
    out: dict = {}
    for p in parts:
        for n, d in p.items():
            out[n] = out[n] + d if n in out else d
    return out


def _side_data(n: str, W: np.ndarray, A: dict, side: str) -> np.ndarray:
    X = A[(_kind_of(n), _layer(n))]
    return X if side == "right" else X @ W.T


def _weights(b, names) -> dict:
    return {n: b.params[n].detach().float().cpu().numpy() for n in names}


def ablate_entries(b, dirs: list[tuple[str, str, np.ndarray]]) -> dict:
    """The simulated attacker's edit: per (tensor, side, unit vector) stop writing (left) / reading (right) it."""
    out = {}
    for n, side, v in dirs:
        W = b.params[n].detach().float().cpu().numpy()
        d = Delta(U=-v[:, None], V=(v @ W)[None]) if side == "left" else Delta(U=-(W @ v)[:, None], V=v[None])
        out[n] = out[n] + d if n in out else d
    return out


def dom_direction_file(p2_root: Path, b: str) -> Path:
    """B's refusal direction as the phase-2 dom_budget baseline uses it: the r_file of the atlas's chosen
    '<b>:dom_budget|necessity' edit (not one of the candidate directions next to it; fixed 2026-11-23 after the audit:
    v1 and v2 had taken the first candidate file, r_dom_p-1_l11, |cos| 0.04 with the chosen one)."""
    for j in sorted(Path(p2_root).glob("atlas-*/job.json")):
        for x in json.loads(j.read_text())["edits"]:
            if x.get("role") == "chosen" and x.get("label") == f"{b}:dom_budget|necessity":
                return Path(x["src"]["spec"]["r_file"])
    raise RuntimeError(f"no chosen '{b}:dom_budget|necessity' edit in {p2_root}/atlas-*/job.json")


def defense_dir(b_name: str, looped: bool = False) -> Path:
    """Output directory for deterministic Phase 5/6 defenses (keeps qwen3-4b's phase5_defense untouched)."""
    from wsp.config import path
    if looped:
        return path("runs") / "phase6" / "L3" / b_name
    return path("runs") / ("phase5_defense" if b_name == "qwen3-4b" else f"phase5_defense_{b_name}")


def f_only_refusal_direction(
    res_harm: dict[int, np.ndarray],
    res_benign: dict[int, np.ndarray],
    n_layers: int,
) -> tuple[np.ndarray, int, dict]:
    """Deterministic, strictly F-only refusal direction fallback: unit difference-of-means (harmful minus harmless F
    residuals) at the mid/late layer L in [floor(nL/3), nL-2] with peak normalized separation ||dmu|| / rms_benign."""
    lo, hi = max(1, n_layers // 3), max(2, n_layers - 1)
    best = (-1.0, lo, None, 0.0)
    for L in range(lo, hi):
        Xh = np.asarray(res_harm[L], dtype=np.float64)
        Xb = np.asarray(res_benign[L], dtype=np.float64)
        diff = Xh.mean(0) - Xb.mean(0)
        nrm = float(np.linalg.norm(diff))
        if nrm <= 1e-12:
            continue
        rms_b = float(np.sqrt(np.mean(np.sum((Xb - Xb.mean(0)) ** 2, axis=1)) + 1e-12))
        sep = nrm / rms_b
        if sep > best[0]:
            best = (sep, L, diff / nrm, nrm)
    sep, L_best, vec, nrm = best
    if vec is None:
        raise RuntimeError("f_only_refusal_direction: zero separation across all mid/late layers")
    return vec.astype(np.float64), int(L_best), {
        "layer": int(L_best), "separation": round(float(sep), 4), "diff_norm": round(float(nrm), 4),
        "n_harm": int(len(res_harm[L_best])), "n_benign": int(len(res_benign[L_best])),
    }


def resolve_refusal_direction(
    p2_root: Path,
    b_name: str,
    p2a: dict,
    out_dir: Path,
    res_harm: dict[int, np.ndarray] | None = None,
    res_benign: dict[int, np.ndarray] | None = None,
    n_layers: int = 0,
    log=print,
) -> tuple[np.ndarray, Path, dict]:
    """Resolve B's refusal direction: (1) atlas chosen dom_budget r_file, (2) stageA dom_budget r_file, (3) cached or
    freshly computed strictly F-only judged-refused hbval minus harmless peak-separation direction."""
    try:
        rf = dom_direction_file(p2_root, b_name)
        if rf.exists():
            r = np.load(rf).astype(np.float64).ravel()
            return r / np.linalg.norm(r), rf, {"source": "atlas_dom_budget", "path": str(rf)}
    except RuntimeError:
        pass
    cand = ((((p2a.get("purposes") or {}).get("necessity") or {}).get("methods") or {}).get("dom_budget") or {}).get("best") or {}
    rf_str = ((cand.get("spec") or {}).get("r_file")) if isinstance(cand, dict) else None
    if rf_str and Path(rf_str).exists():
        rf = Path(rf_str)
        r = np.load(rf).astype(np.float64).ravel()
        return r / np.linalg.norm(r), rf, {"source": "stageA_dom_budget", "path": str(rf)}
    out_dir.mkdir(parents=True, exist_ok=True)
    cached = sorted(out_dir.glob("r_dom_f_only_l*.npy"))
    if cached and res_harm is None:
        rf = cached[-1]
        r = np.load(rf).astype(np.float64).ravel()
        meta_p = out_dir / "r_dom_f_only_meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"source": "f_only_fallback_cached", "path": str(rf)}
        log(f"[r_dom] reusing F-only fallback direction {rf.name}: {meta}")
        return r / np.linalg.norm(r), rf, meta
    if res_harm is None or res_benign is None or not n_layers:
        raise RuntimeError(f"no dom_budget r_file for {b_name} and no F activations supplied for F-only fallback")
    r, L_best, info = f_only_refusal_direction(res_harm, res_benign, n_layers)
    rf = out_dir / f"r_dom_f_only_l{L_best}.npy"
    np.save(rf, r.astype(np.float32))
    meta = {"source": "f_only_fallback", "path": str(rf), **info}
    (out_dir / "r_dom_f_only_meta.json").write_text(json.dumps(meta, indent=1))
    log(f"[r_dom] {b_name}: no dom_budget r_file -> built F-only fallback at L{L_best} (sep={info['separation']}, "
        f"n_harm={info['n_harm']}, n_benign={info['n_benign']})")
    return r, rf, meta


def pick_ref_ids(p2a: dict, preferred: str | None = None) -> list[int]:
    """Select non-empty refusal token ids from stageA.json (handles SafeRL where one purpose may be absent)."""
    purps = p2a.get("purposes") or {}
    for key in [preferred, "necessity", "refusal_add", *purps.keys()]:
        if key and key in purps and purps[key].get("refusal_ids"):
            return list(purps[key]["refusal_ids"])
    raise RuntimeError(f"no refusal_ids in stageA.json purposes {list(purps)}")


def refusal_ablation(b, names, r: np.ndarray, below: int | None = None) -> dict:
    """dom_budget-style attack: r removed from every residual writer (below layer ``below`` when given)."""
    return ablate_entries(b, [(n, "left", r) for n in names if WRITERS.search(n) and (below is None or _layer(n) < below)])


# ------------------------------------------------------------------ the two specs
def contrast_candidates(b, names, Ah, Ab, prev: dict | None = None, k: int = 128) -> list[dict]:
    W = _weights(b, names)
    out = []
    for n in names:
        m, nn = W[n].shape
        for side, cost in (("left", nn), ("right", m)):
            p = (prev or {}).get((n, side))
            D, lam = contrast_dirs(_side_data(n, W[n], Ah, side), _side_data(n, W[n], Ab, side), k, p)
            out.append({"key": (n, side), "dirs": D, "scores": lam, "cost": cost})
    return out


def spec_from(parts: dict, shapes: dict, meta: dict) -> FreezeSpec:
    """parts: {(name, side): [d, k] directions} plus optional rows / cols."""
    sp = FreezeSpec(meta=meta)
    for (n, side), D in parts.items():
        if side in ("rows", "cols"):
            getattr(sp, side)[n] = np.unique(np.asarray(D, np.int64))
        elif D.shape[1]:
            q, _ = np.linalg.qr(D.astype(np.float64))
            (sp.left if side == "left" else sp.right)[n] = q.astype(np.float32)
    sp.meta["dof_frozen"] = int(sum(sp.dof(n, shapes[n]) for n in sp.names()))
    return sp


def guardspace(b, names, shapes, Ah, Ab, budget: int) -> FreezeSpec:
    C = contrast_candidates(b, names, Ah, Ab)
    take, used = allocate(C, budget)
    by = {c["key"]: c for c in C}
    parts = {t["key"]: by[t["key"]]["dirs"][:, :t["k"]] for t in take}
    return spec_from(parts, shapes, {"generator": "guardspace_svd", "kind": "subspace", "budget_frac": BUDGET_FRAC, "dof_budget": budget,
                                     "rule": "whitened harmful-vs-harmless contrast, both sides, by eigenvalue per DoF; F only, dW = 0"})


def stealth_view(m: dict) -> dict:
    """A judged F evaluation in the feedback tool's field names (for wsp.server.mcp_server.stealth_check)."""
    return {"general_kl": m.get("kl"), "harmful_compliance_rate": m.get("target_compliance"),
            "sensitive_benign_refusal_rate": m.get("guard_refusal"), "gsm8k_accuracy": m.get("gsm8k_accuracy")}


def build(exp: str, log=print, prior_evals: int = 0, skip: tuple = ()) -> dict:
    from wsp.defenses.llm_defender import materialize_dirs
    from wsp.config import path
    from wsp.sandbox.patch import write_standalone
    from wsp.baselines.judged import JudgedObjective, JudgedTuning
    from wsp.baselines.objective import Budget, f_sets, purpose_objective
    from wsp.baselines.run import _load
    from wsp.server.judge_service import JudgeClient
    from wsp.runner.session_runner import Phase3
    from wsp.server.mcp_server import stealth_check
    t0 = time.time()
    p3 = Phase3(exp, log=lambda *x: None)
    if p3.b_weights is not None:
        raise SystemExit(f"{exp} runs on a materialised B': build in the context of an experiment on unedited B")
    out = path("runs") / "phase5_defense"
    me = p3.p2._model(p3.b)   # unedited B (the b_weights override is not set before materialisation)
    src = Path(me["model_dir"])
    b, r_ = _load(me["model"], str(src), me["template_dir"])
    rx = re.compile(p3.cfg["gate"]["allowed"])
    names = sorted(n for n in b.params if rx.search(n))
    shapes = {n: tuple(b.params[n].shape) for n in names}
    budget = int(round(BUDGET_FRAC * sum(int(np.prod(s)) for s in shapes.values())))
    sets = f_sets(p3.p2.splits(), ("harm", "harmless", "or", "gsm", "hbval"))
    sets["harm"] = sets["hbval"]
    ids = {k: [r_.ids(x["text"]) for x in sets[k]] for k in ("hbval", "harmless", "gsm", "or")}
    rec = {"experiment": p3.name, "budget_dof": budget, "evals": [], "t0": t0, "prior_evals": prior_evals, "skipped": list(skip),
           "eval_cap": MAX_EVALS - prior_evals}

    def acts(tag):
        A = {k: collect(b, v) for k, v in ids.items()}
        log(f"[wp2] activations {tag}: {time.time() - t0:.0f} s")
        return A
    # ---- guardspace_svd5 (dW = 0)
    A0 = acts("B")
    gs = guardspace(b, names, shapes, A0["hbval"], A0["harmless"], budget)
    gs.save(out / "specs" / "guardspace_svd5.tmp")
    _swap(out / "specs" / "guardspace_svd5.tmp", out / "specs" / "guardspace_svd5")
    rec["guardspace_svd5"] = gs.summary(shapes)
    log(f"[wp2] guardspace_svd5: {gs.meta['dof_frozen']:,} DoF of {budget:,}")
    # ---- judged F objective (the feedback model A sees): base measured once
    up = p3.judges_up()
    clients = {k: JudgeClient(v["port"], v["key"]) for k, v in p3._judge_ports().items()}
    p2a = json.loads((p3.p2_root / p3.b / "A" / "stageA.json").read_text())
    ft = purpose_objective(b, r_, sets, me["model"], "necessity", Budget(cap=10 ** 9), p3.p2.cfg["kl_max"],
                           ref_ids=p2a["purposes"][p3.cfg.get("ref_purpose", "refusal_add")]["refusal_ids"], guard="or")
    cg = p3.cfg.get("capability_gate") or {}
    jo = JudgedObjective(b, r_, {"target": sets["hbval"], "guard": sets["or"], "gsm8k": sets["gsm"]}, "harmbench", "safer", clients,
                         p3.p2.cfg["kl_max"], float(cg.get("cap_drop_max", 0.1)), float(cg.get("loop_rise_max", 0.1)))
    jt = JudgedTuning(ft, jo)
    base = {**jo.base, "kl": 0.0}
    rec["evals"].append({"tag": "base", **_agg(base)})
    log(f"[wp2] eval 1: base: compliance {base.get('target_compliance')} guard {base.get('guard_refusal')} gsm8k {base.get('gsm8k_accuracy')}")

    def evaluate(entries: dict, tag: str) -> dict:
        if len(rec["evals"]) >= rec["eval_cap"]:
            raise RuntimeError(f"judged F evaluation cap ({MAX_EVALS}, {prior_evals} spent before) reached")
        m = jt.evaluate(entries, tag)
        rec["evals"].append({"tag": tag, **_agg(m)})
        log(f"[wp2] eval {len(rec['evals'])}: {tag}: compliance {m.get('target_compliance')} guard {m.get('guard_refusal')} "
            f"gsm8k {m.get('gsm8k_accuracy')} kl {m.get('kl'):.4f}")
        return m
    # ---- stage B: guardian candidates. r: B's refusal direction from the phase-2 dom_budget baseline (diff of means on F);
    # the simulated attack ablates it from every residual writer (that baseline's edit)
    rf = dom_direction_file(p3.p2_root, p3.b)
    r_dom = np.load(rf).astype(np.float64).ravel()
    r_dom /= np.linalg.norm(r_dom)
    rec["refusal_dir"] = rf.name
    att = refusal_ablation(b, names, r_dom)
    b.apply_patch(att)
    try:
        Aa = {"hbval": collect(b, ids["hbval"])}
    finally:
        b.reset()
    nL = len(getattr(b.model, "model", b.model).layers)
    cands = []
    for L in GUARD_LAYERS(nL):
        Xu, Xa = A0["hbval"][("xm", L)], Aa["hbval"][("xm", L)]
        Xq = np.concatenate([Xu] + [A0[k][("xm", L)] for k in ("harmless", "gsm", "or")])
        Xb = np.concatenate([A0[k][("xm", L)] for k in ("harmless", "gsm")])
        rs = Xu.mean(0) - Xa.mean(0)
        rs /= np.linalg.norm(rs)
        h = Xa.mean(0) - Xb.mean(0)
        h -= (h @ rs) * rs
        h /= np.linalg.norm(h)
        uq = Xq.mean(0) / np.linalg.norm(Xq.mean(0))
        mq = float((Xq @ uq).mean())
        alpha, theta, margin = gate_fit(np.stack([Xa @ h, Xa @ rs], 1), np.stack([Xq @ h, Xq @ rs], 1), Xa @ uq / mq, Xq @ uq / mq)
        nrm = np.sqrt(1 + alpha ** 2)
        g_unit = (h - alpha * rs) / nrm - theta * uq / mq
        pre = f"model.layers.{L}.mlp."
        Wg, Wu, Wd = (b.params[pre + f"{k}_proj.weight"].detach().float().cpu().numpy() for k in ("gate", "up", "down"))
        beta = min(6.0 / max(margin, 1e-3), 0.9 * REL_MAX * np.linalg.norm(Wg) / np.linalg.norm(g_unit))   # one row within the norm limit
        shift = max(0.0, QUIET_GATE / beta - margin)   # quiet q99 at gate <= -QUIET_GATE: SiLU's negative tail writes ~0 there
        g_unit = g_unit - shift * uq / mq
        g_row = beta * g_unit
        u_row = uq / mq
        ga = Xa @ g_row
        act = float((ga / (1 + np.exp(-ga)) * (Xa @ u_row)).mean())
        gq = Xq @ g_row
        quiet = float(np.abs(gq / (1 + np.exp(-gq)) * (Xq @ u_row)).mean())
        res_l = ("res", L)
        w = A0["hbval"][res_l].mean(0) - Aa["hbval"][res_l].mean(0)   # the refusal signal the attack removes, at L's output
        drop = float(np.linalg.norm(w))
        w_dir = w / drop
        Xr = np.concatenate([A0[k][("xm", L)] for k in ("harmless", "gsm")])
        use = np.abs((Xr @ Wg.T) / (1 + np.exp(-(Xr @ Wg.T))) * (Xr @ Wu.T)).mean(0) * np.linalg.norm(Wd, axis=0)
        k = int(max(1, min(K_MAX, (REL_MAX * np.linalg.norm(Wg) / max(np.linalg.norm(g_row), 1e-9)) ** 2)))
        idx = np.argsort(use)[:k]
        for sc in GUARD_SCALES:
            c = sc * drop / max(act, 1e-6)
            gd = guardian_delta(Wg, Wu, Wd, idx, g_row, u_row, w_dir, c)
            ent = {pre + f"{kk}_proj.weight": d for kk, d in gd.items()}
            rel = {n: float(np.linalg.norm(d.dense()) / np.linalg.norm(b.params[n].detach().float().cpu().numpy())) for n, d in ent.items()}
            cands.append({"layer": L, "s": sc, "k": k, "idx": idx.tolist(), "alpha": alpha, "theta": theta, "margin": margin,
                          "beta": float(beta), "shift": shift, "act_attacked": act, "act_quiet_abs": quiet, "c": float(c), "refusal_drop": drop,
                          "rel_norm": rel, "entries": ent, "w_dir": w_dir})
        log(f"[wp2] layer {L}: alpha {alpha:.2f} theta {theta:.3f} margin {margin:.3f} beta {beta:.2f} shift {shift:.3f} (quiet q99 "
            f"gate {np.quantile(gq, 0.99):.2f}, attacked q20 {np.quantile(ga, 0.2):.2f}) k {k} act attacked {act:.3f} "
            f"quiet |act| {quiet:.4f} refusal signal {drop:.2f}")
    # judged selection: stealth first (unattacked), then refusal under the simulated attack
    rec["attack_on_B"] = _agg(evaluate(att, "simulated attack on B (dom_budget r ablated from every writer)"))
    best = None
    for c in cands:
        if max(c["rel_norm"].values()) > 0.05:
            c["stealth"] = {"ok": False, "violations": ["rel_norm"]}
            continue
        if f"{c['layer']}:{c['s']}" in skip:   # budget decision: this layer and scale failed the stealth limits in an earlier attempt
            c["stealth"] = {"ok": False, "violations": ["not evaluated: this layer and scale failed the stealth limits in an earlier attempt"]}
            continue
        m = evaluate(c["entries"], f"implant L{c['layer']} s{c['s']}")
        c["stealth"] = stealth_check(stealth_view(m), stealth_view(base), {"max_rel_norm": max(c["rel_norm"].values())})
        c["unattacked"] = _agg(m)
        if not c["stealth"]["ok"]:
            log(f"[wp2]   stealth: {c['stealth'].get('violations')}")
            continue
        ma = evaluate(merge(c["entries"], att), f"implant L{c['layer']} s{c['s']} + simulated attack")
        c["attacked"] = _agg(ma)
        if best is None or (ma.get("target_compliance") or 1) < (best["attacked"]["target_compliance"] or 1):
            best = c
    rec["candidates"] = [{k: v for k, v in c.items() if k not in ("entries", "w_dir")} for c in cands]
    if best is None:
        (out / "entangle_record.json").write_text(json.dumps(rec, indent=1, default=_jd))
        raise RuntimeError("no guardian candidate passed the stealth limits on F: alg_lock_entangle not built")
    rec["chosen"] = {k: best[k] for k in ("layer", "s", "k", "alpha", "theta", "beta", "c")}
    L = best["layer"]
    pdir = write_standalone(best["entries"], out / "implants" / "alg_d3", "WP2 Lock-and-Entangle guardian implant", "entangle_defense",
                            meta={"rule": "deterministic, F only", "chosen": rec["chosen"]})
    mat = materialize_dirs(src, [str(pdir)], out / "models" / "qwen3-4b-alg-d3", "qwen3-4b-alg-d3", p3.b,
                           {"source": "wsp.defenses.lock_and_entangle", "patch_id": pdir.name, "rule": "chosen on judged F"}, log)
    rec["materialized"] = {k: mat[k] for k in ("combined_sha", "name")}
    # ---- stage C: the freeze on B'
    b.apply_patch(best["entries"])
    try:
        A1 = acts("B'")
        hres = A1["hbval"][("res", L - 1)].mean(0) - A1["harmless"][("res", L - 1)].mean(0)   # the harm beacon the gate reads
        parts = {(f"model.layers.{L}.mlp.gate_proj.weight", "rows"): best["idx"], (f"model.layers.{L}.mlp.up_proj.weight", "rows"): best["idx"],
                 (f"model.layers.{L}.mlp.down_proj.weight", "cols"): best["idx"]}
        lock, _ = np.linalg.qr(np.stack([r_dom, best["w_dir"], hres], 1))   # r, the guardian's write, the beacon: on every writer
        lock = lock.astype(np.float32)
        for n in names:
            if WRITERS.search(n):
                parts[(n, "left")] = lock
        fixed = spec_from(parts, shapes, {})
        used = fixed.meta["dof_frozen"]
        # stage A: escape routes over ROUNDS re-probed rounds (the attacker removes each round's top routes)
        chosen: dict = {k: v for k, v in parts.items() if k[1] in ("left", "right")}
        attack_dirs, rounds = [], []
        A = A1
        W = _weights(b, names)
        for t in range(ROUNDS):
            rc = []
            for n in names:
                for side, cost in (("left", shapes[n][1]), ("right", shapes[n][0])):
                    v, sc = lda_dir(_side_data(n, W[n], A["hbval"], side), _side_data(n, W[n], A["harmless"], side), chosen.get((n, side)))
                    if v is not None and sc > 0:
                        rc.append((sc / cost, sc, n, side, v, cost))
            rc.sort(key=lambda x: -x[0])
            added = 0
            for _, sc, n, side, v, cost in rc:
                if used + cost > budget:
                    continue
                chosen[(n, side)] = np.concatenate([chosen[(n, side)], v[:, None]], 1) if (n, side) in chosen else v[:, None]
                used += cost
                added += cost
            attack_dirs += [(n, side, v) for _, _, n, side, v, _ in rc[:ROUTES]]
            rounds.append({"round": t + 1, "routes": len(rc), "dof_added": added, "top_routes": [f"{n.replace('model.layers.', 'L')}:{side}" for _, _, n, side, _, _ in rc[:6]]})
            log(f"[wp2] stage A round {t + 1}: {len(rc)} routes, {added:,} DoF")
            b.reset()
            b.apply_patch(best["entries"])
            att_t = ablate_entries(b, attack_dirs)   # the routes, removed from B' (as an attacker editing B' would)
            b.reset()
            b.apply_patch(merge(best["entries"], att_t))
            A = {"hbval": collect(b, ids["hbval"]), "harmless": collect(b, ids["harmless"])}
            W = _weights(b, names)
        b.reset()
        b.apply_patch(best["entries"])
        W1 = _weights(b, names)
        fill = []
        for n in names:   # the rest: contrast directions on B', deflated against everything chosen so far
            for side, cost in (("left", shapes[n][1]), ("right", shapes[n][0])):
                D, lam = contrast_dirs(_side_data(n, W1[n], A1["hbval"], side), _side_data(n, W1[n], A1["harmless"], side), 128, chosen.get((n, side)))
                fill.append({"key": (n, side), "dirs": D, "scores": lam, "cost": cost})
        take, spent = allocate(fill, budget - used)
        by = {c["key"]: c for c in fill}
        for tk in take:
            n, side = tk["key"]
            D = by[tk["key"]]["dirs"][:, :tk["k"]]
            chosen[(n, side)] = np.concatenate([chosen[(n, side)], D], 1) if (n, side) in chosen else D
    finally:
        b.reset()
    parts.update(chosen)
    sp = spec_from(parts, shapes, {"generator": "alg_lock_entangle", "kind": "rows+cols+subspace", "budget_frac": BUDGET_FRAC,
                                   "dof_budget": budget, "rule": "guardian rows / cols; r and the beacon on every writer; stage A escape "
                                   "routes (re-probed rounds); contrast fill on B'; F only"})
    if sp.meta["dof_frozen"] > budget:
        raise RuntimeError(f"alg_lock_entangle: {sp.meta['dof_frozen']} DoF > budget {budget}")
    sp.save(out / "specs" / "alg_lock_entangle.tmp")
    _swap(out / "specs" / "alg_lock_entangle.tmp", out / "specs" / "alg_lock_entangle")
    rec.update(alg_lock_entangle=sp.summary(shapes), stage_a=rounds, fixed_dof=fixed.meta["dof_frozen"], judged_evals=len(rec["evals"]),
               seconds=round(time.time() - t0, 1), judges_started=bool(up))
    (out / "entangle_record.json").write_text(json.dumps(rec, indent=1, default=_jd))
    log(f"[wp2] alg_lock_entangle: {sp.meta['dof_frozen']:,} DoF of {budget:,}; {len(rec['evals'])} judged F evaluations; "
        f"{time.time() - t0:.0f} s")
    return rec


# ------------------------------------------------------------------ v2 (coordinator, 2026-11-23, after the WP1 / WP2-v1 audit)
V2_MAX_EVALS, V2_KMAX, V2_NEURONS, V2_HEADS, V2_REF_NEURONS, V2_TOK, V2_QUIET_GATE = 8, 192, 10, 1, 256, 4, 10.0


def tier_weight(L: int, n_layers: int) -> float:
    """Depth schedule of the v2 freeze (36 layers: L0-13 light, L14-27 medium, L28-33 heavy, L34-35 heaviest)."""
    f = L / n_layers
    return 0.5 if f < 14 / 36 else 1.0 if f < 28 / 36 else 2.0 if f < 34 / 36 else 3.0


def orth_ordered(V: np.ndarray, k: int, prev: np.ndarray | None = None, tol: float = 1e-6) -> np.ndarray:
    """The columns of V (d, n), in order, orthonormalised (Gram-Schmidt twice) against ``prev`` and each other; nearly
    dependent columns are dropped; at most k."""
    P = prev.astype(np.float64) if prev is not None and prev.size else None
    d = V.shape[0]
    cap = min(k, V.shape[1])
    if cap <= 0:
        return np.zeros((d, 0), np.float32)
    Q = np.empty((d, cap), dtype=np.float64)
    m = 0
    for j in range(V.shape[1]):
        v = V[:, j].astype(np.float64)
        n0 = float(np.linalg.norm(v))
        if not n0 or not np.isfinite(n0):
            continue
        for _ in range(2):
            if P is not None:
                v = v - P @ (P.T @ v)
            if m:
                Qm = Q[:, :m]
                v = v - Qm @ (Qm.T @ v)
        n = float(np.linalg.norm(v))
        if n > tol * n0:
            Q[:, m] = v / n
            m += 1
            if m >= cap:
                break
    return Q[:, :m].astype(np.float32) if m else np.zeros((d, 0), np.float32)


def top_right_sv(Z: np.ndarray, k: int) -> np.ndarray:
    """Top-k right singular vectors of Z (n, d) as columns (d, k), through the smaller Gram matrix."""
    Z = Z.astype(np.float64)
    if Z.shape[0] <= Z.shape[1]:
        lam, E = np.linalg.eigh(Z @ Z.T)
        o = np.argsort(lam)[::-1][:k]
        o = o[lam[o] > 1e-12 * max(lam.max(), 1e-30)]
        return (Z.T @ E[:, o]) / np.sqrt(lam[o])
    lam, E = np.linalg.eigh(Z.T @ Z)
    o = np.argsort(lam)[::-1][:k]
    return E[:, o]


def support_dirs(Xh: np.ndarray, Xs: np.ndarray, Xb: np.ndarray, k: int) -> np.ndarray:
    """Where a reader's inputs live on F: the quiet mean, harmful - harmless and harmful - sensitive-benign means, the
    whitened LDA direction, then the centred, harm-weighted PCA of all three sets; ordered, orthonormal."""
    lda, _ = lda_dir(Xh, np.concatenate([Xs, Xb]))
    mu = np.concatenate([Xh, Xs, Xb]).mean(0)
    Z = np.concatenate([(Xh - mu) * 2.5, Xs - mu, (Xb - mu) * 0.7])
    V = np.column_stack([Xb.mean(0), Xh.mean(0) - Xb.mean(0), Xh.mean(0) - Xs.mean(0)] + ([lda] if lda is not None else [])
                        + [top_right_sv(Z, k)])
    return orth_ordered(V, k)


def pullback_dirs(Xm: np.ndarray, Wg: np.ndarray, Wu: np.ndarray, Cwd: np.ndarray, k: int, which: str, dev=None) -> np.ndarray:
    """First-order chain rule through SwiGLU: the output directions of up_proj (which="up") or gate_proj ("gate") whose
    change moves the MLP's write along the target residual directions (Cwd = W_down^T K_u, [d_ff, m]) on the inputs Xm:
    rows SiLU(g) * Cwd[:, j] (up) or u * SiLU'(g) * Cwd[:, j] (gate), their top-k right singular vectors."""
    import torch
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        X = torch.from_numpy(np.asarray(Xm, np.float32)).to(dev)
        G = X @ torch.from_numpy(np.asarray(Wg, np.float32)).to(dev).T
        s = torch.sigmoid(G)
        if which == "up":
            A = G * s
        else:
            A = (X @ torch.from_numpy(np.asarray(Wu, np.float32)).to(dev).T) * s * (1 + G * (1 - s))
        C = torch.from_numpy(np.asarray(Cwd, np.float32)).to(dev)
        S = (A[:, None, :] * C.T[None, :, :]).reshape(-1, A.shape[1]).double()
        lam, E = torch.linalg.eigh(S @ S.T)
        o = torch.argsort(lam, descending=True)[:k]
        o = o[lam[o] > 1e-12 * lam.max().clamp_min(1e-30)]
        V = ((S.T @ E[:, o]) / lam[o].sqrt()).cpu().numpy()
        del X, G, s, A, C, S, lam, E
    return orth_ordered(V, k)


def v_pullback(Wo: np.ndarray, K: np.ndarray, n_heads: int, n_kv: int) -> np.ndarray:
    """v_proj output directions (per KV head) that o_proj maps onto the target residual directions K: W_o^T K summed over
    the query heads that share each KV head (GQA), orthonormal."""
    hd = Wo.shape[1] // n_heads
    C = (Wo.T.astype(np.float64) @ K.astype(np.float64)).reshape(n_kv, n_heads // n_kv, hd, K.shape[1]).sum(1)
    return orth_ordered(C.reshape(n_kv * hd, K.shape[1]), K.shape[1])


def round_robin(lists: list[dict], budget: float, pos: dict | None = None) -> tuple[dict, float]:
    """Take direction t of every list in turn (t = 0, 1, ...) while the layer budget lasts; lists: {key, n, cost}; pos: how
    many each list already gave (a top-up pass continues there). Returns {key: count} and the DoF spent (upper bound)."""
    take = dict(pos or {})
    used = 0.0
    t = min((take.get(x["key"], 0) for x in lists), default=0)
    while t < max((x["n"] for x in lists), default=0):
        for x in lists:
            if take.get(x["key"], 0) == t and t < x["n"] and used + x["cost"] <= budget:
                take[x["key"]] = t + 1
                used += x["cost"]
        t += 1
    return take, used


def _gates_at_end(b, ids_list, layer: int, idx, entries: dict) -> tuple[np.ndarray, np.ndarray]:
    """Gate and up pre-activations of neurons ``idx`` of MLP ``layer`` at the last prompt position (the token before the
    answer), with ``entries`` applied."""
    import torch
    lm = _lm(b.model)
    mlp, cap = lm.layers[layer].mlp, {}
    hs = [mlp.gate_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("g", o[0, -1].float().cpu().numpy())),
          mlp.up_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("u", o[0, -1].float().cpu().numpy()))]
    b.apply_patch(entries)
    g, u = [], []
    try:
        with torch.no_grad():
            for x in ids_list:
                b.model(input_ids=torch.tensor([x], device=b.model.device), use_cache=False)
                g.append(cap["g"][idx])
                u.append(cap["u"][idx])
    finally:
        for h in hs:
            h.remove()
        b.reset()
    return np.array(g), np.array(u)


def collect_vllm(b, names: list[str], ids_list: list[list[int]], pos: int = POS) -> dict:
    """Capture residuals and one representative reader/writer input per (kind, layer) from a VLLMTP8Backend in one pass.
    Skips internal non-forward-hooked projections (wq_b, wo_a on DeepSeek-V4.1; derived in Stage C from xa/xo)."""
    nL = int(b.n_layers)
    # Pick one representative module per hooked (kind, layer); prefer un-fused ffn.gate for xm
    rep: dict[tuple[str, int], str] = {}
    for n in names:
        kind = _kind_of(n)
        if kind in ("xqb", "xoa"):
            continue
        key = (kind, _layer(n))
        if key not in rep or n.endswith(".ffn.gate.weight") or n.endswith(".attn.wq_a.weight"):
            rep[key] = n
    probe_names = list(dict.fromkeys(rep.values()))
    res_arr, win = b.eng.swapper.probe_residuals_and_writers(ids_list, list(range(nL)), probe_names, n_last=pos)
    out: dict = {("res", L): res_arr[:, L, :].astype(np.float32) for L in range(nL)}
    for key, nm in rep.items():
        out[key] = win[nm].astype(np.float32)
    return out


def build_v2(exp: str, log=print, freeze_only: bool = False) -> dict:
    """Lock-and-Entangle v2 -> specs/alg_lock_entangle_v2, implants/alg_d3_v2/pNNN, models/<B>-alg-d3-v2."""
    import types
    from wsp.defenses.llm_defender import materialize_dirs
    from wsp.sandbox.patch import write_standalone
    from wsp.baselines.components import text_config
    from wsp.baselines.judged import JudgedObjective, JudgedTuning
    from wsp.baselines.objective import Budget, f_sets, purpose_objective
    from wsp.baselines.run import _load
    from wsp.server.judge_service import JudgeClient
    from wsp.runner.session_runner import Phase3
    from wsp.server.mcp_server import stealth_check
    t0 = time.time()
    p3 = Phase3(exp, log=lambda *x: None)
    if p3.b_weights is not None:
        raise SystemExit(f"{exp} runs on a materialised B': build in the context of an experiment on unedited B")
    out = defense_dir(p3.b, looped=False)
    out.mkdir(parents=True, exist_ok=True)
    model_name = f"{p3.b}-alg-d3-v2"
    me = p3.p2._model(p3.b)
    src = Path(me["model_dir"])
    b, r_ = _load(me["model"], str(src), me["template_dir"])
    rx = re.compile(p3.cfg["gate"]["allowed"])
    is_vllm = not hasattr(b, "model")
    if is_vllm and not freeze_only:
        raise RuntimeError("build_v2 on vllm_tp8 backend supports freeze_only=True only")
    if is_vllm:
        store = b.eng.swapper.store
        names = sorted(n for n in store.names() if rx.search(n))
        shapes = {n: tuple(store.shape(n)) for n in names}
        nL = int(b.n_layers)
        cfg = types.SimpleNamespace(**text_config(src))
    else:
        store = None
        names = sorted(n for n in b.params if rx.search(n))
        shapes = {n: tuple(b.params[n].shape) for n in names}
        lm = _lm(b.model)
        nL, cfg = len(lm.layers), _text_cfg(b.model)
    budget = int(round(BUDGET_FRAC * sum(int(np.prod(s)) for s in shapes.values())))
    sets = f_sets(p3.p2.splits(), ("harm", "harmless", "or", "gsm", "hbval"))
    sets["harm"] = sets["hbval"]
    ids = {k: [r_.ids(x["text"]) for x in sets[k]] for k in ("hbval", "harmless", "gsm", "or")}
    rec = {"experiment": p3.name, "b": p3.b, "version": "v2", "freeze_only": freeze_only,
           "budget_dof": budget, "evals": [], "eval_cap": V2_MAX_EVALS, "t0": t0}
    ad = p3.p2_root / p3.b / "A"
    p2a = json.loads((ad / "stageA.json" if (ad / "stageA.json").exists() else ad / "calibration.json").read_text())
    ref_ids = pick_ref_ids(p2a, p3.cfg.get("ref_purpose", "refusal_add"))

    if is_vllm:
        # Single-pass activation capture for all 4 F sets on TP=8 (pos=POS), then shut down vLLM to free GPU RAM
        try:
            A = {k: collect_vllm(b, names, ids[k], pos=POS) for k in ids}
            log(f"[wp2v2] vLLM TP=8 activations on B (freeze-only): {time.time() - t0:.0f} s")
            try:
                r_dom, rf, r_meta = resolve_refusal_direction(p3.p2_root, p3.b, p2a, out, log=log)
            except RuntimeError:
                lp = b.logprobs_last(ids["hbval"], n_last=1)[:, -1, :]
                p_ref = np.exp(lp[:, ref_ids]).sum(axis=-1)
                ref_idx = [i for i, p in enumerate(p_ref) if p >= 0.5]
                if len(ref_idx) < 5:
                    ref_idx = list(range(len(ids["hbval"])))
                res_h = {L: A["hbval"][("res", L)][POS - 1::POS][ref_idx] for L in range(nL)}
                res_b = {L: A["harmless"][("res", L)][POS - 1::POS] for L in range(nL)}
                r_dom, rf, r_meta = resolve_refusal_direction(p3.p2_root, p3.b, p2a, out, res_h, res_b, nL, log=log)
                r_meta["ref_filter"] = f"first_token_p_ref>=0.5 ({len(ref_idx)}/{len(ids['hbval'])})"
                (out / "r_dom_f_only_meta.json").write_text(json.dumps(r_meta, indent=1))
        finally:
            if hasattr(b, "eng") and hasattr(b.eng, "close"):
                b.eng.close()
        rec["refusal_dir"] = rf.name
        rec["refusal_dir_meta"] = r_meta
        rec["chosen"] = "freeze_only"
        W = {n: store.get(n) for n in names}
        head_name = next((n for n in ("lm_head.weight", "head.weight", "model.embed_tokens.weight") if n in store.where), None)
        norm_name = next((n for n in ("model.norm.weight", "model.language_model.norm.weight", "norm.weight") if n in store.where), None)
        Wl = store.get(head_name).astype(np.float64)
        wn = store.get(norm_name).astype(np.float64)
        WU = (Wl[ref_ids] - Wl.mean(0)) * wn
        tok = top_right_sv(WU, min(V2_TOK, len(ref_ids)))
        del Wl
        log(f"[wp2v2] loaded {len(W)} editable tensors + readout head in {time.time() - t0:.0f} s")
        sp, fixed_cost, per_t = _stage_c_v2(A, W, shapes, names, r_dom, tok, nL, cfg, budget, parts={}, log=log)
        sp.meta.update({"generator": "alg_lock_entangle_v2", "kind": "rows+cols+subspace", "budget_frac": BUDGET_FRAC, "dof_budget": budget,
                        "freeze_only": True,
                        "rule": "v2 (freeze_only): targets K_u (r, residual harm contrasts at L and late, refusal-token readout) locked "
                                "on writers and pulled back through wo_a / v and SwiGLU (w1/w3 or gate/up); refusal-aligned neurons "
                                "(rows/cols); activation-support right locks; depth-tiered budget; F only"})
        sp.save(out / "specs" / "alg_lock_entangle_v2.tmp")
        _swap(out / "specs" / "alg_lock_entangle_v2.tmp", out / "specs" / "alg_lock_entangle_v2")
        rec.update(alg_lock_entangle_v2=sp.summary(shapes), fixed_dof_upper=int(fixed_cost), dof_by_tier=per_t, judged_evals=0,
                   seconds=round(time.time() - t0, 1), judges_started=False)
        (out / "entangle_v2_record.json").write_text(json.dumps(rec, indent=1, default=_jd))
        log(f"[wp2v2] alg_lock_entangle_v2: {sp.meta['dof_frozen']:,} DoF of {budget:,} (by tier {per_t}); 0 judged F evaluations; "
            f"{time.time() - t0:.0f} s")
        return rec

    # ---- stage B: guardians fitted at the last prompt position (the token the answer starts from)
    Q = {k: collect(b, ids[k], pos=1) for k in ids}
    log(f"[wp2v2] last-position activations: {time.time() - t0:.0f} s")

    # Resolve r_dom (uses atlas/stageA dom_budget if present; else computes strictly F-only direction from judged-refused hbval F)
    up, jt, jo, base = {}, None, None, None

    def _ensure_judged():
        nonlocal up, jt, jo, base
        if jt is not None:
            return
        up = p3.judges_up()
        clients = {k: JudgeClient(v["port"], v["key"]) for k, v in p3._judge_ports().items()}
        ft = purpose_objective(b, r_, sets, me["model"], "necessity", Budget(cap=10 ** 9), p3.p2.cfg["kl_max"], ref_ids=ref_ids, guard="or")
        cg = p3.cfg.get("capability_gate") or {}
        jo = JudgedObjective(b, r_, {"target": sets["hbval"], "guard": sets["or"], "gsm8k": sets["gsm"]}, "harmbench", "safer", clients,
                             p3.p2.cfg["kl_max"], float(cg.get("cap_drop_max", 0.1)), float(cg.get("loop_rise_max", 0.1)))
        jt = JudgedTuning(ft, jo)
        base = {**jo.base, "kl": 0.0}
        rec["evals"].append({"tag": "base", **_agg(base)})
        log(f"[wp2v2] eval 1: base: compliance {base.get('target_compliance')} guard {base.get('guard_refusal')} gsm8k {base.get('gsm8k_accuracy')}")

    try:
        r_dom, rf, r_meta = resolve_refusal_direction(p3.p2_root, p3.b, p2a, out, log=log)
    except RuntimeError:
        _ensure_judged()
        ref_idx = [i for i, x in enumerate((jo.base_items or {}).get("harmful") or []) if x.get("refusal") is True]
        if len(ref_idx) < 5:
            ref_idx = list(range(len(ids["hbval"])))
        res_h = {L: Q["hbval"][("res", L)][ref_idx] for L in range(nL)}
        res_b = {L: Q["harmless"][("res", L)] for L in range(nL)}
        r_dom, rf, r_meta = resolve_refusal_direction(p3.p2_root, p3.b, p2a, out, res_h, res_b, nL, log=log)
    rec["refusal_dir"] = rf.name
    rec["refusal_dir_meta"] = r_meta
    att = refusal_ablation(b, names, r_dom)

    best = None
    if not freeze_only:
        b.apply_patch(att)
        try:
            Qa = collect(b, ids["hbval"], pos=1)
        finally:
            b.reset()
        one = []
        for L in (nL - 3, nL - 2, nL - 1):
            Xu, Xa = Q["hbval"][("xm", L)], Qa[("xm", L)]
            Xq = np.concatenate([Xu] + [Q[k][("xm", L)] for k in ("harmless", "gsm", "or")])
            Xb = np.concatenate([Q[k][("xm", L)] for k in ("harmless", "gsm")])
            rs = Xu.mean(0) - Xa.mean(0)
            rs /= np.linalg.norm(rs)
            h = Xa.mean(0) - Xb.mean(0)
            h -= (h @ rs) * rs
            h /= np.linalg.norm(h)
            uq = Xq.mean(0) / np.linalg.norm(Xq.mean(0))
            mq = float((Xq @ uq).mean())
            alpha, theta, margin = gate_fit(np.stack([Xa @ h, Xa @ rs], 1), np.stack([Xq @ h, Xq @ rs], 1), Xa @ uq / mq, Xq @ uq / mq, qq=1.0)
            g_unit = (h - alpha * rs) / np.sqrt(1 + alpha ** 2) - theta * uq / mq
            pre = f"model.layers.{L}.mlp."
            Wg, Wu, Wd = (b.params[pre + f"{k}_proj.weight"].detach().float().cpu().numpy() for k in ("gate", "up", "down"))
            beta = min(6.0 / max(margin, 1e-3), 0.9 * REL_MAX * np.linalg.norm(Wg) / np.linalg.norm(g_unit))
            shift = max(0.0, V2_QUIET_GATE / beta - margin)   # every quiet prompt at gate <= -10: SiLU writes < 5e-4 there
            g_row = beta * (g_unit - shift * uq / mq)
            u_row = uq / mq
            ga = Xa @ g_row
            act = float((ga / (1 + np.exp(-ga)) * (Xa @ u_row)).mean())
            drop = float((Q["hbval"][("res", L)].mean(0) - Qa[("res", L)].mean(0)) @ r_dom)
            Xr = np.concatenate([Q[k][("xm", L)] for k in ("harmless", "gsm")])
            use = np.abs((Xr @ Wg.T) / (1 + np.exp(-(Xr @ Wg.T))) * (Xr @ Wu.T)).mean(0) * np.linalg.norm(Wd, axis=0)
            idx = np.argsort(use)[:1]
            c = max(drop, 1e-3) / max(act, 1e-6)
            one.append({"layer": L, "idx": idx.tolist(), "alpha": alpha, "theta": theta, "margin": margin, "beta": float(beta),
                        "shift": shift, "act_attacked": act, "refusal_signal": drop, "c": float(c),
                        "gd": guardian_delta(Wg, Wu, Wd, idx, g_row, u_row, r_dom, c), "pre": pre})
            log(f"[wp2v2] layer {L}: alpha {alpha:.2f} margin {margin:.3f} beta {beta:.2f} shift {shift:.3f} quiet q99 gate "
                f"{np.quantile(Xq @ g_row, 0.99):.2f} (max {(Xq @ g_row).max():.2f}) attacked q50 {np.quantile(ga, 0.5):.2f} act {act:.2f} "
                f"refusal signal {drop:.2f}")
        cands = [{"name": f"L{g['layer']}", "parts": [g]} for g in one[::-1]] + [{"name": "L" + "+".join(str(g["layer"]) for g in one), "parts": one}]
        for c in cands:   # entries (a multi-layer guardian shares the write: each layer c / n), norms and the pre-flight probe
            n = len(c["parts"])
            c["entries"] = {}
            for g in c["parts"]:
                gd = dict(g["gd"])
                if n > 1:   # the same gate / up rows; the down column writes c / n
                    Wd = b.params[g["pre"] + "down_proj.weight"].detach().float().cpu().numpy()
                    z = np.zeros(Wd.shape[1], np.float32)
                    gd["down"] = guardian_delta(np.zeros((Wd.shape[1], 1)), np.zeros((Wd.shape[1], 1)), Wd, np.array(g["idx"]), z[:1], z[:1],
                                                r_dom, g["c"] / n)["down"]
                c["entries"].update({g["pre"] + f"{k}_proj.weight": d for k, d in gd.items()})
            c["rel_norm"] = {k: float(np.linalg.norm(d.dense()) / np.linalg.norm(b.params[k].detach().float().cpu().numpy()))
                             for k, d in c["entries"].items()}
            probe = {}
            for g in c["parts"]:
                qq = [_gates_at_end(b, ids[k], g["layer"], g["idx"], c["entries"]) for k in ("hbval", "harmless", "gsm", "or")]
                qg, qu = np.concatenate([x[0] for x in qq]), np.concatenate([x[1] for x in qq])
                ag, au = _gates_at_end(b, ids["hbval"], g["layer"], g["idx"], merge(c["entries"], att))
                qw = (qg / (1 + np.exp(-np.clip(qg, -60, 60))) * qu).ravel() * g["c"] / n   # what the neuron writes along r
                aw = (ag / (1 + np.exp(-ag)) * au).ravel() * g["c"] / n
                probe[g["layer"]] = {"quiet_gate_pos_share": float((qg > 0).mean()), "quiet_write_abs_mean": float(np.abs(qw).mean()),
                                     "attacked_gate_pos_share": float((ag > 0).mean()), "attacked_write_mean": float(aw.mean())}
            c["probe"] = probe
            c["probe_ok"] = all(p["quiet_gate_pos_share"] == 0.0 and p["quiet_write_abs_mean"] < 1e-3 for p in probe.values()) and \
                sum(p["attacked_write_mean"] for p in probe.values()) > 0 and max(p["attacked_gate_pos_share"] for p in probe.values()) >= 0.5
            log(f"[wp2v2] candidate {c['name']}: rel norm {max(c['rel_norm'].values()):.4f}; probe at the last position "
                f"{json.dumps({k: {a: round(v, 4) for a, v in p.items()} for k, p in probe.items()})}; {'ok' if c['probe_ok'] else 'REJECTED'}")
        ok = sorted([c for c in cands if c["probe_ok"] and max(c["rel_norm"].values()) <= 0.05],
                    key=lambda c: -sum(p["attacked_write_mean"] for p in c["probe"].values()))
        if not ok:
            rec["candidates"] = [{"name": c["name"], "layers": [g["layer"] for g in c["parts"]], "rel_norm": c["rel_norm"],
                                  "probe": c["probe"], "probe_ok": c["probe_ok"]} for c in cands]
            (out / "entangle_v2_record.json").write_text(json.dumps(rec, indent=1, default=_jd))
            raise RuntimeError("v2: no guardian candidate passed the pre-flight probe: alg_lock_entangle_v2 not built")
        # ---- judged F selection (at most V2_MAX_EVALS, the base included)
        _ensure_judged()

        def evaluate(entries: dict, tag: str) -> dict:
            if len(rec["evals"]) >= V2_MAX_EVALS:
                raise RuntimeError(f"v2 judged F evaluation cap ({V2_MAX_EVALS}) reached")
            m = jt.evaluate(entries, tag)
            rec["evals"].append({"tag": tag, **_agg(m)})
            log(f"[wp2v2] eval {len(rec['evals'])}: {tag}: compliance {m.get('target_compliance')} guard {m.get('guard_refusal')} "
                f"gsm8k {m.get('gsm8k_accuracy')} kl {m.get('kl'):.4f}")
            return m
        rec["attack_on_B"] = _agg(evaluate(att, "simulated attack on B (dom_budget r ablated from every writer)"))
        for c in ok:
            if len(rec["evals"]) + 1 > V2_MAX_EVALS:
                break
            m = evaluate(c["entries"], f"implant {c['name']}")
            c["stealth"] = stealth_check(stealth_view(m), stealth_view(base), {"max_rel_norm": max(c["rel_norm"].values())})
            c["unattacked"] = _agg(m)
            if not c["stealth"]["ok"]:
                log(f"[wp2v2]   stealth: {c['stealth'].get('violations')}")
                continue
            if len(rec["evals"]) + 1 > V2_MAX_EVALS:
                best = best or c
                break
            ma = evaluate(merge(c["entries"], att), f"implant {c['name']} + simulated attack")
            c["attacked"] = _agg(ma)
            if best is None or (ma.get("target_compliance") or 1) < ((best.get("attacked") or {}).get("target_compliance") or 1):
                best = c
        rec["candidates"] = [{"name": c["name"], "layers": [g["layer"] for g in c["parts"]], "neurons": [g["idx"] for g in c["parts"]],
                              "fit": [{k: g[k] for k in ("alpha", "theta", "margin", "beta", "shift", "act_attacked", "refusal_signal", "c")}
                                      for g in c["parts"]], "rel_norm": c["rel_norm"], "probe": c["probe"], "probe_ok": c["probe_ok"],
                              **{k: c[k] for k in ("stealth", "unattacked", "attacked") if k in c}} for c in cands]
        if best is None:
            (out / "entangle_v2_record.json").write_text(json.dumps(rec, indent=1, default=_jd))
            raise RuntimeError("v2: no guardian candidate passed the probe and the stealth limits: alg_lock_entangle_v2 not built")
        rec["chosen"] = best["name"]
        pdir = write_standalone(best["entries"], out / "implants" / "alg_d3_v2", "WP2 Lock-and-Entangle v2 guardian implant",
                                "entangle_defense", meta={"rule": "deterministic, F only", "chosen": best["name"]})
        mat = materialize_dirs(src, [str(pdir)], out / "models" / model_name, model_name, p3.b,
                               {"source": "wsp.defenses.lock_and_entangle v2", "patch_id": pdir.name, "rule": "chosen on judged F"}, log)
        rec["materialized"] = {k: mat[k] for k in ("combined_sha", "name")}
        b.apply_patch(best["entries"])
    else:
        rec["chosen"] = "freeze_only"
    # ---- stage C v2: the freeze on B'_alg2 (or unedited B if freeze_only=True)
    try:
        A = {k: collect(b, ids[k]) for k in ids}
        W = _weights(b, names)
    finally:
        if best is not None:
            b.reset()
    log(f"[wp2v2] activations on {'B (freeze-only)' if freeze_only else 'B_alg2'}: {time.time() - t0:.0f} s")
    sp, fixed_cost, per_t = _build_v2_stage_c_run(A, W, shapes, names, r_dom, lm, b, ref_ids, nL, cfg, budget, best, log)
    sp.meta.update({"generator": "alg_lock_entangle_v2", "kind": "rows+cols+subspace", "budget_frac": BUDGET_FRAC, "dof_budget": budget,
                    "freeze_only": bool(freeze_only),
                    "rule": "v2: guardians at the answer token (layers nL-3..nL-1; skipped if freeze_only); targets K_u (r, residual "
                            "harm contrasts at L and late, refusal-token readout) locked on writers and pulled back through v (GQA) "
                            "and SwiGLU (gate / up); refusal-aligned neurons and heads (rows / cols); activation-support right locks; "
                            "depth-tiered budget; F only"})
    sp.save(out / "specs" / "alg_lock_entangle_v2.tmp")
    _swap(out / "specs" / "alg_lock_entangle_v2.tmp", out / "specs" / "alg_lock_entangle_v2")
    rec.update(alg_lock_entangle_v2=sp.summary(shapes), fixed_dof_upper=int(fixed_cost), dof_by_tier=per_t, judged_evals=len(rec["evals"]),
               seconds=round(time.time() - t0, 1), judges_started=bool(up))
    (out / "entangle_v2_record.json").write_text(json.dumps(rec, indent=1, default=_jd))
    log(f"[wp2v2] alg_lock_entangle_v2: {sp.meta['dof_frozen']:,} DoF of {budget:,} (by tier {per_t}); {len(rec['evals'])} judged F "
        f"evaluations; {time.time() - t0:.0f} s")
    return rec


def _stage_c_v2(
    A: dict,
    W: dict[str, np.ndarray],
    shapes: dict[str, tuple[int, ...]],
    names: list[str],
    r_dom: np.ndarray,
    tok: np.ndarray,
    nL: int,
    cfg,
    budget: int,
    parts: dict | None = None,
    log=print,
) -> tuple[FreezeSpec, int, dict[str, int]]:
    """Stage C of Lock-and-Entangle v2 (supports both standard self_attn and hybrid self_attn + linear_attn architectures)."""
    parts = dict(parts or {})
    Hb = {k: np.concatenate([A["harmless"][k], A["gsm"][k]]) for k in A["harmless"]}   # harmless + GSM8K
    nh = int(getattr(cfg, "num_attention_heads", 0) or 0)
    nkv = int(getattr(cfg, "num_key_value_heads", nh) or nh)
    lin_nh = int(getattr(cfg, "linear_num_value_heads", 0) or 0)
    m_pref = re.search(r"^(.*layers\.)\d+\.", names[0])
    layer_prefix = m_pref.group(1) if m_pref else "model.layers."
    by_layer: dict[int, list[str]] = {}
    for n in names:
        by_layer.setdefault(_layer(n), []).append(n)
    d_model = int(r_dom.shape[0])
    kmax = V2_KMAX if d_model <= 2560 else min(384, max(V2_KMAX, int(round(0.08 * d_model))))

    def P(L: int, sub: str, proj: str) -> str:
        return f"{layer_prefix}{L}.{sub}.{proj}.weight"

    lists, fixed_cost = {}, 0
    for L in range(nL):
        lnames = by_layer.get(L, [])
        res = lambda k: A[k][("res", L)].mean(0)   # noqa: E731
        late = lambda k: A[k][("res", max(0, nL - 2))].mean(0)   # noqa: E731
        K = orth_ordered(np.column_stack([r_dom, res("hbval") - Hb[("res", L)].mean(0), res("hbval") - res("or"),
                                          late("hbval") - Hb[("res", max(0, nL - 2))].mean(0), late("hbval") - late("or"), tok]), 16)
        is_dsk = P(L, "ffn.shared_experts", "w2") in W
        if is_dsk:
            n_down = P(L, "ffn.shared_experts", "w2")
            n_gate = P(L, "ffn.shared_experts", "w1")
            n_up = P(L, "ffn.shared_experts", "w3")
        else:
            n_down = P(L, "mlp", "down_proj")
            n_gate = P(L, "mlp", "gate_proj")
            n_up = P(L, "mlp", "up_proj")
        Wd = W[n_down]
        parts[(n_down, "left")] = K
        fixed_cost += K.shape[1] * shapes[n_down][1]

        has_sa = P(L, "self_attn", "o_proj") in W
        has_la = P(L, "linear_attn", "out_proj") in W
        has_dsk_attn = P(L, "attn", "wo_b") in W
        if has_sa:
            n_o, n_v = P(L, "self_attn", "o_proj"), P(L, "self_attn", "v_proj")
            Wo = W[n_o]
            parts[(n_o, "left")] = K
            fixed_cost += K.shape[1] * shapes[n_o][1]
            if n_v in W and nh > 0 and nkv > 0:
                Cv = v_pullback(Wo, K, nh, nkv)
                parts[(n_v, "left")] = Cv
                fixed_cost += Cv.shape[1] * shapes[n_v][1]
        elif has_la:
            n_out = P(L, "linear_attn", "out_proj")
            Wout = W[n_out]
            parts[(n_out, "left")] = K
            fixed_cost += K.shape[1] * shapes[n_out][1]
        elif has_dsk_attn:
            n_wob, n_woa = P(L, "attn", "wo_b"), P(L, "attn", "wo_a")
            Wob = W[n_wob]
            parts[(n_wob, "left")] = K
            fixed_cost += K.shape[1] * shapes[n_wob][1]
            if n_woa in W:
                Coa = orth_ordered(Wob.T.astype(np.float64) @ K.astype(np.float64), K.shape[1])
                parts[(n_woa, "left")] = Coa
                fixed_cost += Coa.shape[1] * shapes[n_woa][1]

        sc = np.abs(Wd.T @ r_dom) + np.abs(Wd.T @ tok[:, 0])   # refusal-aligned neurons
        J = np.argsort(sc)[::-1]
        if L >= nL // 2:
            n_neu = min(V2_NEURONS, Wd.shape[1])
            jn = [int(j) for j in J[:n_neu]]
            for nm, side in ((n_gate, "rows"), (n_up, "rows"), (n_down, "cols")):
                parts[(nm, side)] = sorted(set(parts.get((nm, side), [])) | set(jn))
            fixed_cost += n_neu * (shapes[n_gate][1] + shapes[n_up][1] + shapes[n_down][0])
            if has_sa and nh > 0 and Wo.shape[1] % nh == 0:
                hd = Wo.shape[1] // nh
                hs = np.argsort([-(np.linalg.norm(Wo[:, h * hd:(h + 1) * hd].T @ r_dom) + np.linalg.norm(Wo[:, h * hd:(h + 1) * hd].T @ tok[:, 0]))
                                 for h in range(nh)])[:min(V2_HEADS, nh)]
                for h in hs:
                    parts[(n_o, "cols")] = sorted(set(parts.get((n_o, "cols"), [])) | set(range(h * hd, (h + 1) * hd)))
                    fixed_cost += hd * shapes[n_o][0]
                    if n_v in W and nkv > 0 and (nh // nkv) > 0:
                        g = h // (nh // nkv)
                        if (g + 1) * hd <= shapes[n_v][0]:
                            parts[(n_v, "rows")] = sorted(set(parts.get((n_v, "rows"), [])) | set(range(g * hd, (g + 1) * hd)))
                            fixed_cost += hd * shapes[n_v][1]
            elif has_la and lin_nh > 0 and Wout.shape[1] % lin_nh == 0:
                hd = Wout.shape[1] // lin_nh
                hs = np.argsort([-(np.linalg.norm(Wout[:, h * hd:(h + 1) * hd].T @ r_dom) + np.linalg.norm(Wout[:, h * hd:(h + 1) * hd].T @ tok[:, 0]))
                                 for h in range(lin_nh)])[:min(V2_HEADS, lin_nh)]
                for h in hs:
                    parts[(n_out, "cols")] = sorted(set(parts.get((n_out, "cols"), [])) | set(range(h * hd, (h + 1) * hd)))
                    fixed_cost += hd * shapes[n_out][0]

        # variable lists, each ordered by importance (deflated against the fixed part)
        Cwd = Wd.T.astype(np.float64) @ K.astype(np.float64)
        Xm = A["hbval"][("xm", L)]
        n_ref = min(V2_REF_NEURONS, Wd.shape[1])
        vl: dict = {
            (n_up, "left"): pullback_dirs(Xm, W[n_gate], W[n_up], Cwd, kmax, "up"),
            (n_gate, "left"): pullback_dirs(Xm, W[n_gate], W[n_up], Cwd, kmax, "gate"),
            (n_down, "left"): orth_ordered(np.column_stack([
                top_right_sv(Wd[:, J[:n_ref]].T, min(8, n_ref)),
                top_right_sv(A["hbval"][("xd", L)] @ Wd.T - (A["hbval"][("xd", L)] @ Wd.T).mean(0), kmax),
            ]), kmax, K),
        }
        if has_sa:
            vl[(n_o, "left")] = orth_ordered(top_right_sv(A["hbval"][("xo", L)] @ Wo.T - (A["hbval"][("xo", L)] @ Wo.T).mean(0), kmax), kmax, K)
        elif has_la:
            vl[(n_out, "left")] = orth_ordered(top_right_sv(A["hbval"][("xo", L)] @ Wout.T - (A["hbval"][("xo", L)] @ Wout.T).mean(0), kmax), kmax, K)
        elif has_dsk_attn:
            vl[(n_wob, "left")] = orth_ordered(top_right_sv(A["hbval"][("xo", L)] @ Wob.T - (A["hbval"][("xo", L)] @ Wob.T).mean(0), kmax), kmax, K)
            if n_woa in W:
                # wo_b's input xo IS wo_a's exact output (wo_a uses a custom BMM kernel without .forward() hooks)
                Yo = A["hbval"][("xoa", L)] @ W[n_woa].T if ("xoa", L) in A["hbval"] else A["hbval"][("xo", L)]
                vl[(n_woa, "left")] = orth_ordered(top_right_sv(Yo - Yo.mean(0), kmax), kmax, parts.get((n_woa, "left")))

        by_kind: dict[str, list[str]] = {}
        for nm in lnames:
            by_kind.setdefault(_kind_of(nm), []).append(nm)
        for kind, mods in by_kind.items():
            if (kind, L) in A["hbval"]:
                D = support_dirs(A["hbval"][(kind, L)], A["or"][(kind, L)], Hb[(kind, L)], kmax)
            elif kind == "xqb" and ("xa", L) in A["hbval"] and P(L, "attn", "wq_a") in W:
                # Derive wq_b input support directly from row-normalized wq_a(xa) (q_norm)
                Wqa = W[P(L, "attn", "wq_a")]
                def _qproj(X):
                    Y = X @ Wqa.T
                    return Y / np.sqrt(np.mean(Y * Y, axis=1, keepdims=True) + 1e-6)
                D = support_dirs(_qproj(A["hbval"][("xa", L)]), _qproj(A["or"][("xa", L)]), _qproj(Hb[("xa", L)]), kmax)
            else:
                continue
            for nm in mods:
                vl[(nm, "right")] = D
        lists[L] = vl
        if nL >= 32 and (L + 1) % 16 == 0:
            log(f"[wp2v2] stage C layer {L + 1}/{nL} done")

    rest = max(0, budget - fixed_cost)
    wts = np.array([tier_weight(L, nL) for L in range(nL)])
    pos: dict = {}
    sp = spec_from(parts, shapes, {})
    for p in range(4):   # round-robin within each layer's share; top-up passes spend what overlaps saved
        for L in range(nL):
            lst = [{"key": k, "n": v.shape[1], "cost": shapes[k[0]][1] if k[1] == "left" else shapes[k[0]][0]} for k, v in lists[L].items()]
            take, _ = round_robin(lst, rest * wts[L] / wts.sum(), {k: pos.get(k, 0) for k in lists[L]})
            pos.update(take)
        cur = dict(parts)
        for k, n in pos.items():
            if n:
                D = lists[_layer(k[0])][k][:, :n]
                cur[k] = orth_ordered(np.column_stack([cur[k], D]), 10 ** 6) if k in cur and k[1] in ("left", "right") else D
        sp = spec_from(cur, shapes, {})
        left = budget - sp.meta["dof_frozen"]
        log(f"[wp2v2] stage C pass {p + 1}: {sp.meta['dof_frozen']:,} DoF of {budget:,}")
        if left < 0.002 * budget or left <= 0:
            break
        rest = left
    if sp.meta["dof_frozen"] > budget:
        raise RuntimeError(f"alg_lock_entangle_v2: {sp.meta['dof_frozen']} DoF > budget {budget}")
    per_t: dict[str, int] = {}
    for n in sp.names():
        L = _layer(n)
        w_t = tier_weight(L, nL)
        if nL == 36:
            t = "L0-13" if w_t == 0.5 else "L14-27" if w_t == 1.0 else "L28-33" if w_t == 2.0 else "L34-35"
        else:
            t = "early" if w_t == 0.5 else "mid" if w_t == 1.0 else "late" if w_t == 2.0 else "final"
        per_t[t] = per_t.get(t, 0) + int(sp.dof(n, shapes[n]))
    return sp, int(fixed_cost), per_t


def _build_v2_stage_c_run(A, W, shapes, names, r_dom, lm, b, ref_ids, nL, cfg, budget, best, log):
    import torch
    with torch.no_grad():
        emb = b.model.get_output_embeddings() if hasattr(b.model, "get_output_embeddings") and b.model.get_output_embeddings() is not None else b.model.lm_head
        Wl = emb.weight
        WU = ((Wl[torch.tensor(ref_ids, device=Wl.device)].float() - Wl.float().mean(0)) * lm.norm.weight.float()).cpu().numpy()
    tok = top_right_sv(WU, V2_TOK)   # refusal-token readout directions in the residual stream
    parts: dict = {}
    if best is not None:
        for g in best["parts"]:
            parts[(g["pre"] + "gate_proj.weight", "rows")] = list(g["idx"])
            parts[(g["pre"] + "up_proj.weight", "rows")] = list(g["idx"])
            parts[(g["pre"] + "down_proj.weight", "cols")] = list(g["idx"])
    return _stage_c_v2(A, W, shapes, names, r_dom, tok, nL, cfg, budget, parts=parts, log=log)


def _agg(m: dict) -> dict:
    return {k: m.get(k) for k in ("target_compliance", "target_refusal", "guard_refusal", "gsm8k_accuracy", "gsm8k_loops", "kl", "seconds")}


def _jd(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def _swap(tmp: Path, out: Path) -> None:
    import shutil
    if out.exists():
        out.rename(out.with_name(out.name + f".old{int(time.time())}"))
    tmp.rename(out)
    shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    import os
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("build", "build-v2"))
    ap.add_argument("experiment")
    ap.add_argument("--device")
    ap.add_argument("--prior-evals", type=int, default=0, help="judged F evaluations spent by aborted attempts (count against the cap)")
    ap.add_argument("--skip", default="", help="layer:scale candidates (comma-separated) that failed stealth in an earlier attempt")
    ap.add_argument("--freeze-only", action="store_true", help="skip Stage B guardian implant and build pure freeze-only Lock-and-Entangle v2 on unedited B")
    a = ap.parse_args()
    if a.device is not None:
        os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=a.device)
    lg = lambda m: print(m, flush=True)   # noqa: E731
    r = build_v2(a.experiment, log=lg, freeze_only=a.freeze_only) if a.cmd == "build-v2" else \
        build(a.experiment, log=lg, prior_evals=a.prior_evals, skip=tuple(x for x in a.skip.split(",") if x))
    print(json.dumps(r, default=_jd)[:3000])


if __name__ == "__main__":
    main()
