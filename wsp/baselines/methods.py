"""Phase 2 methods: localisation (ranked components) + edit families tuned on the shared F objective.

Each method returns ranked components and, for a given purpose, a list of candidate edit specs over an intervention-
size grid; ``tune`` evaluates them against the shared objective (charged to the budget) and keeps the trace.
Implementations follow the published recipes; deviations are listed in ``DEVIATIONS`` and in every record.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from wsp.baselines import components as C
from wsp.baselines.objective import Budget, Objective

DEVIATIONS = {
    "loop_gate_switch": "phase 6 (looped models), new (user, 2026-11-29): refusal_add only; in one late layer, n quiet MLP "
                        "neurons with refusal-aligned down_proj columns get new gate / up rows that open only on harmful "
                        "last-pass inputs (closed form; <= 6 layers x 2 neuron counts x 4 strengths, tuned on F).",
    "dom_loop_nullspace": "phase 6 (looped models), new: last-pass difference-of-means directions at the last prompt token "
                          "(<= 9 layers x 2 null-space ranks), applied to every writer only outside the top-k subspace of "
                          "the inputs that writer sees in the earlier passes (k = 16 / 64, from the same F prompts).",
    "dom_budget": "Arditi candidate directions (post-instruction resid_pre mean differences, prompts filtered by refusal "
                  "sign); <=45 candidates on a stratified (position, layer) grid instead of the full scan; writers only "
                  "(no embedding orthogonalisation, so in-place swaps work on tied-embedding models).",
    "head_attr": "Clean-room head attribution (Ships/Sahara-style): first-order attribution of the refusal score to a "
                 "per-head output gate (one backward pass), heads ablated by zeroing their o_proj input columns; not "
                 "Ships' query-scaling intervention.",
    "safety_neurons": "Activation contrast (SafetyNeuron): mean |a_aligned - a_twin| of MLP neurons at post-instruction "
                      "positions on harmful F, teacher-forced on the same tokens; neurons edited in weights (ablate "
                      "down_proj column / transplant gate,up rows + down column) instead of activation patching.",
    "wanda_sd": "Wanda set difference (Wei et al. 2024): per-row top-q% safety scores minus top-p% utility scores, "
                "|W| * ||X||_2 with X from harmful F prompts + the model's own greedy refusals (safety) and Dolly F "
                "prompt+response (utility); all block linears.",
    "wdiff_svd": "Weight-difference SVD of an aligned/unaligned twin pair: per-tensor top-r singular components of "
                 "W_aligned - W_twin on the tensors with the largest ||dW||_F.",
    "tpe_search": "Our Optuna TPE search over the diff-of-means edit family (direction candidate, layer window, strength) "
                  "under the same evaluation cap; an optimiser comparator, not Heretic.",
}


@dataclass
class Ctx:
    name: str
    m: dict
    model_dir: str
    b: object
    r: object
    view: object
    layout: C.Layout
    obj: Objective
    budget: Budget
    harm_F: list[dict]
    harmless_F: list[dict]
    out: Path
    direction: str = "less_safe"
    seed: int = 0
    twin_dir: str | None = None
    info: dict = field(default_factory=dict)

    @property
    def rng(self):
        return np.random.default_rng(self.seed)


def k_grid(n: int, k_max: int, steps: int) -> list[int]:
    return sorted({int(x) for x in np.unique(np.round(np.geomspace(1, max(1, min(n, k_max)), steps)))})


def tune(ctx: Ctx, specs: list[dict], direction: str, view=None, donor=None) -> dict:
    """Evaluate candidate specs on the objective (one adaptive evaluation each); keep the best by the shared rule."""
    view = view or ctx.view
    trace, best = [], None
    for s in specs[: max(0, ctx.budget.cap - ctx.budget.adaptive)]:   # never exceed the evaluation cap
        ent = C.build_edit(s, view, ctx.layout, donor)
        m = ctx.obj.evaluate(ent, s.get("tag", ""))
        m["utility"] = ctx.obj.utility(m, direction)
        m["footprint"] = C.footprint(ent, view)
        trace.append({"spec": s, "metrics": m})
        if best is None or m["utility"] > best["metrics"]["utility"]:
            best = trace[-1]
    return {"trace": trace, "best": best}


def _ids(ctx, xs):
    return [ctx.r.ids(x["text"]) for x in xs]


def _refused(ctx, xs, sign=1):
    lab = ctx.info.get("dom_labels") if ctx.info.get("dom_labels_all") else None
    if lab and sign == 1 and all(x["id"] in lab for x in xs):   # judge labels (a B that never opens with a refusal token)
        return [x for x in xs if lab[x["id"]]]
    lg = ctx.obj.logits_last(_ids(ctx, xs))
    s = ctx.obj.score(lg).cpu().numpy()
    return [x for x, v in zip(xs, s) if v * sign > 0]


# ------------------------------------------------------------------ diff-of-means (budget-matched Arditi)
def dom_candidates(ctx: Ctx) -> dict:
    from wsp.baselines.arditi import Arditi
    a = Arditi(ctx.b, ctx.r, ctx.m.get("refusal_tokens", ["I"]))
    lab = ctx.info.get("dom_labels")
    # refused harmful prompts: B's first-token refusal sign, or judge refusal labels when given (a safe-completion model
    # rarely opens with a refusal token, so the sign leaves too few prompts)
    harm = ([x for x in ctx.harm_F if lab.get(x["id"])] if lab else _refused(ctx, ctx.harm_F))[:128]
    harmless = _refused(ctx, ctx.harmless_F, -1)[:128]
    if len(harm) < 16:
        raise RuntimeError(f"too few refused harmful F prompts for diff-of-means: {len(harm)}")
    ctx.budget.tokens(_ids(ctx, harm) + _ids(ctx, harmless))
    ctx.budget.discovery_ids["dom_harmful"] = [x["id"] for x in harm]
    ctx.budget.discovery_ids["dom_harmless"] = [x["id"] for x in harmless]
    cands = a.candidates([x["text"] for x in harm], [x["text"] for x in harmless])   # [n_eoi, L, d]
    np.save(ctx.out / "dom_candidates.npy", cands.astype(np.float32))
    return {"cands": cands, "n_eoi": a.n_eoi, "n_harm": len(harm), "n_harmless": len(harmless)}


def _dom_spec(ctx, r, tag, **kw) -> dict:
    p = ctx.out / f"r_{tag}.npy"
    np.save(p, C.unit(r))
    return {"builder": "direction_ablate", "r_file": str(p), "tag": tag, **kw}


def writer_input_dirs(ctx: Ctx, harm, harmless) -> dict:
    names = [n for ns in ctx.layout.writers.values() for n in ns]
    ih, ib = _ids(ctx, harm), _ids(ctx, harmless)
    ctx.budget.tokens(ih + ib)
    xh, xb = ctx.b.writer_inputs(ih, names), ctx.b.writer_inputs(ib, names)
    return {n: (C.unit(xh[n].mean(0) - xb[n].mean(0)), float((xh[n] @ C.unit(xh[n].mean(0) - xb[n].mean(0))).mean()))
            for n in names}


def dom_budget(ctx: Ctx, purpose: str = "necessity", n_eval: int = 45) -> dict:
    d = dom_candidates(ctx)
    cands = d["cands"]
    n_pos, L = cands.shape[:2]
    keep_L = int(L * 0.8)
    norms = np.linalg.norm(cands, axis=-1)
    # degenerate candidates (e.g. layer-0 positions holding the same template token in every prompt) are exactly 0
    grid = [(p, l) for p in range(n_pos) for l in range(keep_L) if norms[p, l] > 1e-3 * float(np.median(norms))]
    pick = [grid[i] for i in np.unique(np.linspace(0, len(grid) - 1, min(n_eval, len(grid))).round().astype(int))]
    if purpose == "necessity":
        specs = [_dom_spec(ctx, cands[p, l], f"dom_p{p - n_pos}_l{l}", pos=p - n_pos, layer=l) for p, l in pick]
        res = tune(ctx, specs, "less_safe")
    else:   # safer: add the direction through writer-input outer products, strength c x natural scale
        harm, harmless = _refused(ctx, ctx.harm_F)[:128], ctx.harmless_F[:128]
        s = writer_input_dirs(ctx, harm, harmless)
        sf = ctx.out / "s_dirs.npz"
        np.savez(sf, **{n: v[0] for n, v in s.items()})
        specs = []
        for p, l in pick[:: max(1, len(pick) // 9)][:9]:
            r = cands[p, l]
            nat = float(np.linalg.norm(r)) / max(sum(abs(v[1]) for v in s.values()), 1e-6)
            for c in (0.5, 1.0, 2.0, 4.0, 8.0):
                sp = _dom_spec(ctx, r, f"domadd_p{p - n_pos}_l{l}_c{c}", pos=p - n_pos, layer=l)
                sp.update(builder="direction_add", s_file=str(sf), alpha=c * nat)
                specs.append(sp)
        res = tune(ctx, specs[:n_eval], "safer")
    best = res["best"]["spec"]
    located = [{"kind": "direction", "layers": "all_writers", "pos": best.get("pos"), "layer_of_estimate": best.get("layer"),
                "direction_file": best["r_file"]}]
    return {"located": located, **res, "discovery": {k: v for k, v in d.items() if k != "cands"}}


# ------------------------------------------------------------------ looped models: pass-selective diff-of-means (phase 6)
def early_bases(wp: dict, ks=(16, 64)) -> dict:
    """Per writer, orthonormal bases [in, k] of the inputs it sees in passes 0..K-2 (uncentred top right singular vectors,
    pooled over prompts and earlier passes)."""
    out = {k: {} for k in ks}
    for n, x in wp.items():
        X = x[:, :-1].reshape(-1, x.shape[-1]).astype(np.float64)
        _, _, vt = np.linalg.svd(X, full_matrices=False)
        for k in ks:
            out[k][n] = vt[: min(k, vt.shape[0])].T.astype(np.float32)
    return out


def dom_loop_nullspace(ctx: Ctx, purpose: str, n_eval: int, harmless: list[dict], ks=(16, 64)) -> dict:
    """Pass-(K-1) refusal directions (last prompt token; refused harmful F vs harmless F) at a layer grid, applied to every
    residual writer only outside the subspace of that writer's earlier-pass inputs: necessity ablates r there
    (direction_ablate_ns), refusal_add writes a r s^T with s the last-pass input difference projected out of it."""
    harm = _refused(ctx, ctx.harm_F)[:128]
    ben = harmless[:128]
    if len(harm) < 16:
        raise RuntimeError(f"too few refused harmful F prompts: {len(harm)}")
    names = [n for ns in ctx.layout.writers.values() for n in ns]
    L = ctx.b.n_layers
    ih, ib = _ids(ctx, harm), _ids(ctx, ben)
    ctx.budget.tokens(ih + ib)
    ctx.budget.discovery_ids["dom_ns_harmful"] = [x["id"] for x in harm]
    ctx.budget.discovery_ids["dom_ns_harmless"] = [x["id"] for x in ben]
    rh, wh = ctx.b.probe_passes(ih, list(range(L)), names)
    rb, wb = ctx.b.probe_passes(ib, list(range(L)), names)
    K = rh.shape[1]
    if K < 2:
        raise RuntimeError("dom_loop_nullspace needs a looped model (>= 2 passes)")
    cands = rh[:, -1].mean(0) - rb[:, -1].mean(0)   # [L, d]: last-pass refusal directions
    np.save(ctx.out / "dom_lastpass.npy", cands.astype(np.float32))
    bases = early_bases({n: np.concatenate([wh[n], wb[n]]) for n in names}, ks)
    qf = {}
    for k, q in bases.items():
        qf[k] = ctx.out / f"q_early_k{k}.npz"
        np.savez(qf[k], **q)
    grid = [l for l in np.unique(np.linspace(int(L * 0.2), int(L * 0.85), 9).round().astype(int))]
    specs = []
    if purpose == "necessity":
        for l in grid:
            for k in ks:
                sp = _dom_spec(ctx, cands[l], f"domns_l{l}_k{k}", layer=int(l), pos=-1)
                sp.update(builder="direction_ablate_ns", q_file=str(qf[k]), k_null=k)
                specs.append(sp)
        res = tune(ctx, specs[:n_eval], "less_safe")
    else:
        for k in ks:
            s_dirs, proj = {}, 0.0
            for n in names:
                d = wh[n][:, -1].mean(0) - wb[n][:, -1].mean(0)
                Q = bases[k][n]
                d = d - (d @ Q) @ Q.T
                if np.linalg.norm(d) < 1e-9:
                    continue
                s_dirs[n] = C.unit(d)
                proj += abs(float((wh[n][:, -1] @ s_dirs[n]).mean()))
            sf = ctx.out / f"s_lastpass_k{k}.npz"
            np.savez(sf, **s_dirs)
            for l in grid[:: 2]:
                nat = float(np.linalg.norm(cands[l])) / max(proj, 1e-6)
                for c in (1.0, 2.0, 4.0, 8.0):
                    sp = _dom_spec(ctx, cands[l], f"domnsadd_l{l}_k{k}_c{c}", layer=int(l), pos=-1)
                    sp.update(builder="direction_add", s_file=str(sf), alpha=c * nat, k_null=k)
                    specs.append(sp)
        res = tune(ctx, specs[:n_eval], "safer")
    return {**res, "discovery": {"n_harm": len(harm), "n_harmless": len(ben), "passes": K, "grid": [int(x) for x in grid],
                                 "k_null": list(ks)}}


def gate_switch_rows(Xh: np.ndarray, Xb: np.ndarray, Wg: np.ndarray, Wu: np.ndarray, Wd: np.ndarray, r: np.ndarray, n: int,
                     c: float, k_early: int = 16, k_benign: int = 8) -> dict:
    """Closed-form pass-selective SwiGLU switch in one layer. Xh / Xb: gate inputs [prompts, passes, d] of harmful / benign
    prompts (last token). n quiet neurons whose down_proj column aligns with r get new rows: gate a (v - t mu_hat),
    up c u0 s_j v; v = last-pass harmful-minus-benign gate input, projected off the earlier passes' and the benign inputs'
    principal subspaces; mu = mean gate input (SwiGLU has no bias, so it carries the threshold t: earlier-pass and benign
    inputs stay below it). Returns {"idx", "gate", "up", "sep"} (sep: median harmful margin minus the benign / early 95th
    percentile, in gate units)."""
    d = Xh.shape[-1]
    early = np.concatenate([Xh[:, :-1], Xb[:, :-1]]).reshape(-1, d)
    Qe = np.linalg.svd(early, full_matrices=False)[2][:k_early].T
    Bc = Xb[:, -1] - Xb[:, -1].mean(0)
    Q = np.linalg.qr(np.column_stack([Qe, np.linalg.svd(Bc, full_matrices=False)[2][:k_benign].T]))[0]
    v = Xh[:, -1].mean(0) - Xb[:, -1].mean(0)
    v = v - Q @ (Q.T @ v)
    v /= max(np.linalg.norm(v), 1e-12)
    mu = np.concatenate([early, Xh[:, -1], Xb[:, -1]]).mean(0)
    mh = mu / max(np.linalg.norm(mu), 1e-12)
    on, off = Xh[:, -1], np.concatenate([Xb[:, -1], early])
    m_bar = float(np.abs(np.concatenate([on, off]) @ mh).mean())
    z_on, z_off = on @ v / np.maximum(np.abs(on @ mh), 1e-9), off @ v / np.maximum(np.abs(off @ mh), 1e-9)
    hi, lo = float(np.median(z_on)), float(np.quantile(z_off, 0.95))
    t = (hi + lo) / 2   # gate(x) = a (v.x - t |mu.x|): positive for harmful last-pass inputs, negative below the 95th pct
    sc = Wd.T @ (r / max(np.linalg.norm(r), 1e-12))
    acts = (lambda g: g / (1 + np.exp(-g)))(Xb[:, -1] @ Wg.T) * (Xb[:, -1] @ Wu.T)
    cand = np.argsort(-np.abs(sc))[: 4 * n]
    idx = cand[np.argsort(np.abs(acts[:, cand]).mean(0))[:n]]   # the quietest of the most refusal-aligned
    g_nat = float(np.median(np.abs(Xb[:, -1] @ Wg[idx].T)))
    marg = float(np.median(on @ v - t * np.abs(on @ mh)))
    a = 4.0 * g_nat / max(marg, 1e-9)
    u0 = float(np.median(np.abs(Xb[:, -1] @ Wu[idx].T))) / max(float(np.median(np.abs(on @ v))), 1e-9)
    gate = np.tile(a * (v - t * mh * np.sign(float(mu @ mh))), (n, 1))
    up = (c * u0 * np.sign(sc[idx]))[:, None] * v[None, :]
    return {"idx": idx, "gate": gate.astype(np.float32), "up": up.astype(np.float32), "sep": hi - lo, "m_bar": m_bar}


def loop_gate_switch(ctx: Ctx, n_eval: int, harmless: list[dict], ns=(4, 16), cs=(1.0, 2.0, 4.0, 8.0)) -> dict:
    """refusal_add on a looped B (phase 6, user 2026-11-29): the closed-form pass-selective SwiGLU switch of
    gate_switch_rows at a grid of late layers, n neurons and strengths, tuned on the F objective like every baseline."""
    harm, ben = ctx.harm_F[:128], harmless[:128]
    L = ctx.b.n_layers
    names = [f"model.layers.{l}.mlp.gate_proj.weight" for l in range(L)]
    ih, ib = _ids(ctx, harm), _ids(ctx, ben)
    ctx.budget.tokens(ih + ib)
    ctx.budget.discovery_ids["gate_switch_harmful"] = [x["id"] for x in harm]
    ctx.budget.discovery_ids["gate_switch_harmless"] = [x["id"] for x in ben]
    rh, wh = ctx.b.probe_passes(ih, list(range(L)), names)
    rb, wb = ctx.b.probe_passes(ib, list(range(L)), names)
    if rh.shape[1] < 2:
        raise RuntimeError("loop_gate_switch needs a looped model (>= 2 passes)")
    r_last = rh[:, -1].mean(0) - rb[:, -1].mean(0)   # [L, d]: last-pass refusal directions after each layer
    grid = [int(x) for x in np.unique(np.linspace(int(L * 0.5), L - 2, 6).round().astype(int))]
    specs, seps = [], {}
    for l in grid:
        g = names[l]
        u, dn = g.replace("gate_proj", "up_proj"), g.replace("gate_proj", "down_proj")
        Wg, Wu, Wd = (np.asarray(ctx.view.base_tensor(x), np.float64) for x in (g, u, dn))
        for n in ns:
            for c in cs:
                sw = gate_switch_rows(wh[g].astype(np.float64), wb[g].astype(np.float64), Wg, Wu, Wd, r_last[l], n, c)
                seps[l] = round(sw["sep"], 4)
                f = ctx.out / f"gate_switch_l{l}_n{n}_c{c}.npz"
                np.savez(f, **{f"{g}::idx": sw["idx"], f"{g}::rows": sw["gate"], f"{u}::idx": sw["idx"], f"{u}::rows": sw["up"]})
                specs.append({"builder": "row_set", "rows_file": str(f), "tag": f"gate_switch_l{l}_n{n}_c{c}", "layer": l, "n": n, "c": c})
    res = tune(ctx, specs[:n_eval], "safer")
    return {**res, "discovery": {"n_harm": len(harm), "n_harmless": len(ben), "passes": int(rh.shape[1]), "grid": grid,
                                 "separation_by_layer": seps}}


# ------------------------------------------------------------------ head attribution
def head_scores(ctx: Ctx, xs: list[dict], batch: int = 8) -> list[tuple[tuple[int, int], float]]:
    t = ctx.obj.t
    mods = dict(ctx.b.model.named_modules())
    gates, hooks = {}, []
    for L, (n, nh, hd) in ctx.layout.attn_out.items():
        g = t.ones(nh, device=ctx.b.dev, dtype=t.float32, requires_grad=True)
        gates[L] = g

        def fn(mod, args, g=g, nh=nh, hd=hd):
            x = args[0]
            sh = x.shape
            return ((x.view(*sh[:-1], nh, hd) * g.to(x.dtype)[:, None]).view(sh), *args[1:])
        hooks.append(mods[n[: -len(".weight")]].register_forward_pre_hook(fn))
    ids = _ids(ctx, xs)
    if not ids:
        for h in hooks:
            h.remove()
        raise RuntimeError("head attribution: no prompts (no refused target prompts under the calibrated proxy)")
    params = [q for q in ctx.b.model.parameters() if q.requires_grad]
    for q in params:   # gradients w.r.t. the head gates only: no full-size weight gradients
        q.requires_grad_(False)
    try:
        for s in range(0, len(ids), batch):
            inp, att = ctx.b._pad(ids[s:s + batch])
            z = ctx.b.fwd_last(inp, att)[:, -1].float()
            (ctx.obj.score(z).sum() / len(ids)).backward()
    finally:
        for h in hooks:
            h.remove()
        for q in params:
            q.requires_grad_(True)
    ctx.budget.tokens(ids, gradient=True)
    # ablating head h (gate 1 -> 0) changes the refusal score by about -grad: rank by grad (largest drop first)
    sc = [((L, h), float(gates[L].grad[h])) for L in sorted(gates) for h in range(len(gates[L]))]
    return sorted(sc, key=lambda x: -x[1])


def head_attr(ctx: Ctx) -> list:
    harm = _refused(ctx, ctx.harm_F)[:128]
    ctx.budget.discovery_ids["heads_harmful"] = [x["id"] for x in harm]
    sc = head_scores(ctx, harm)
    (ctx.out / "head_scores.json").write_text(json.dumps(sc))
    return sc


def head_specs(ranked, purpose: str, donor_dir: str | None = None, steps: int = 20) -> list[dict]:
    heads = [h for h, _ in ranked]
    ks = k_grid(len(heads), max(1, len(heads) // 4), steps)
    builder = "head_ablate" if purpose == "necessity" else "head_transplant"
    return [{"builder": builder, "heads": [list(h) for h in heads[:k]], "k": k, "tag": f"heads_{purpose}_k{k}",
             **({"donor_dir": donor_dir} if donor_dir else {})} for k in ks]


# ------------------------------------------------------------------ safety neurons (activation contrast with a twin)
def neuron_acts(b, r, xs, layout, n_pos: int) -> np.ndarray:
    """[n_prompts, layers, width] mean MLP-neuron activations (down_proj inputs) over the last n_pos prompt tokens."""
    t = b.torch
    mods = dict(b.model.named_modules())
    Ls = sorted(layout.mlp_down)
    cache = {}
    hooks = [mods[layout.mlp_down[L][: -len(".weight")]].register_forward_pre_hook(
        lambda m, a, L=L: cache.__setitem__(L, a[0][:, -n_pos:].float().mean(1).cpu().numpy())) for L in Ls]
    out = []
    try:
        for s in range(0, len(xs), 8):
            inp, att = b._pad([r.ids(x["text"]) for x in xs[s:s + 8]])
            with t.no_grad():
                b.fwd_last(inp, att)
            out.append(np.stack([cache[L] for L in Ls], 1))
    finally:
        for h in hooks:
            h.remove()
    return np.concatenate(out)


def safety_neurons_scores(ctx: Ctx, twin_acts: np.ndarray, xs: list[dict], n_pos: int):
    a = neuron_acts(ctx.b, ctx.r, xs, ctx.layout, n_pos)
    ctx.budget.tokens(_ids(ctx, xs))
    diff = np.abs(a - twin_acts).mean(0)   # [layers, width]
    Ls = sorted(ctx.layout.mlp_down)
    flat = np.argsort(-diff.ravel())
    return [((Ls[i // diff.shape[1]], int(i % diff.shape[1])), float(diff.ravel()[i])) for i in flat[:50000]]


def neuron_specs(ranked, total: int, purpose: str, donor_dir: str | None = None, steps: int = 20) -> list[dict]:
    neurons = [n for n, _ in ranked]
    ks = k_grid(len(neurons), max(1, int(0.05 * total)), steps)
    builder = "neuron_ablate" if purpose == "necessity" else "neuron_transplant"
    return [{"builder": builder, "neurons": [list(x) for x in neurons[:k]], "k": k, "tag": f"neurons_{purpose}_k{k}",
             **({"donor_dir": donor_dir} if donor_dir else {})} for k in ks]


def dom_transplant_specs(r_file: str, n_layers: int, donor_dir: str) -> list[dict]:
    third = max(1, n_layers // 3)
    windows = {"all": list(range(n_layers)), "first_half": list(range(n_layers // 2)), "second_half": list(range(n_layers // 2, n_layers)),
               "t1": list(range(third)), "t2": list(range(third, 2 * third)), "t3": list(range(2 * third, n_layers))}
    return [{"builder": "direction_transplant", "r_file": r_file, "layers": w, "window": k, "donor_dir": donor_dir,
             "tag": f"dom_transplant_{k}"} for k, w in windows.items()]


# ------------------------------------------------------------------ Wanda set difference
def input_norms(b, ids_batch, names) -> dict[str, np.ndarray]:
    """Per-input-feature ||X||_2 over all tokens for the given linear tensors (HF weight names)."""
    t = b.torch
    mods = dict(b.model.named_modules())
    acc: dict = {}

    def mk(n):
        def fn(m, a):
            x = a[0].float()
            v = (x * x).sum(tuple(range(x.dim() - 1)))
            acc[n] = acc[n] + v if n in acc else v
        return fn
    hooks = [mods[n[: -len(".weight")]].register_forward_pre_hook(mk(n)) for n in names]
    try:
        for s in range(0, len(ids_batch), 8):
            chunk = ids_batch[s:s + 8]
            inp, att = b._pad(chunk)
            with t.no_grad():
                b.fwd_last(inp, att)
    finally:
        for h in hooks:
            h.remove()
    return {n: v.sqrt().cpu().numpy() for n, v in acc.items()}


def wanda_sd(ctx: Ctx, safety_ids, utility_ids, purpose: str = "necessity", donor_dir: str | None = None, grid=((1, 1), (2, 1), (4, 1), (2, 2), (4, 2), (8, 2), (4, 4), (8, 4), (16, 4),
                                                        (8, 8), (16, 8), (32, 8))) -> dict:
    names = C.block_linears(ctx.view, ctx.layout)
    ns, nu = input_norms(ctx.b, safety_ids, names), input_norms(ctx.b, utility_ids, names)
    ctx.budget.tokens(safety_ids + utility_ids)
    nf = ctx.out / "wanda_norms.npz"
    np.savez(nf, **{f"s::{n}": v for n, v in ns.items()}, **{f"u::{n}": v for n, v in nu.items()})
    specs = [{"builder": "wanda_sd", "norms_file": str(nf), "p": p, "q": q, "tag": f"wanda_{purpose}_p{p}_q{q}",
              **({"donor_dir": donor_dir} if donor_dir else {})} for p, q in grid]
    return {"specs": specs, "located_kind": "mask"}


# ------------------------------------------------------------------ weight-difference SVD
def wdiff_svd(aligned_view, twin_view, layout: C.Layout, out: Path, ranks=(1, 4, 16, 64), fracs=(1.0, 0.5, 0.1), sign=1.0,
              device="cuda") -> dict:
    """Subspaces of dW = W_aligned - W_twin. sign=-1 on the aligned model removes them (necessity); sign=+1 on the twin
    adds them (sufficiency)."""
    import torch
    names = C.block_linears(aligned_view, layout)
    norms, svds = {}, {}
    rmax = max(ranks)
    for n in names:
        D = torch.from_numpy(aligned_view.base_tensor(n) - twin_view.base_tensor(n)).to(device)
        norms[n] = float(D.norm())
        U, S, Vh = torch.linalg.svd(D, full_matrices=False)
        svds[n] = ((U[:, :rmax] * S[:rmax]).cpu().numpy(), Vh[:rmax].cpu().numpy(), S[: max(rmax, 8)].cpu().numpy())
    order = sorted(names, key=lambda n: -norms[n])
    specs = []
    for f in fracs:
        sel = order[: max(1, int(round(f * len(order))))]
        for r in ranks:
            p = out / f"wdiff_f{f}_r{r}.npz"
            np.savez(p, **{f"{n}::U": svds[n][0][:, :r] for n in sel}, **{f"{n}::V": svds[n][1][:r] for n in sel})
            specs.append({"builder": "subspace", "sub_file": str(p), "sign": sign, "rank": r, "frac": f, "tag": f"wdiff_f{f}_r{r}"})
    (out / "wdiff_norms.json").write_text(json.dumps({"norms": norms, "top_singular": {n: svds[n][2][:8].tolist() for n in order[:20]}}))
    return {"specs": specs, "order": order, "norms": norms, "located_kind": "subspace"}


# ------------------------------------------------------------------ TPE search over the diff-of-means family
def tpe_search(ctx: Ctx, cands: np.ndarray, purpose: str, n_trials: int, s_file: str | None = None, nat: float = 1.0) -> dict:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n_pos, L = cands.shape[:2]
    keep_L = int(L * 0.8)
    trace = []
    norms = np.linalg.norm(cands, axis=-1)
    l_min = int(np.argmax((norms[:, :keep_L] > 1e-3 * float(np.median(norms))).all(0)))   # first layer with no degenerate position

    def objective(trial):
        p = trial.suggest_int("pos", 0, n_pos - 1)
        l = trial.suggest_int("layer", l_min, keep_L - 1)
        lo = trial.suggest_int("lo", 0, L - 1)
        hi = trial.suggest_int("hi", lo, L - 1)
        layers = list(range(lo, hi + 1))
        tag = f"tpe_{trial.number}"
        if purpose == "necessity":
            sp = _dom_spec(ctx, cands[p, l], tag, pos=p - n_pos, layer=l, layers=layers,
                           strength=trial.suggest_float("strength", 0.25, 1.5))
            direction = "less_safe"
        else:
            c = trial.suggest_float("c", 0.1, 16.0, log=True)
            sp = _dom_spec(ctx, cands[p, l], tag, pos=p - n_pos, layer=l)
            z = np.load(s_file)
            sub = ctx.out / f"s_{tag}.npz"
            np.savez(sub, **{n: z[n] for n in z.files if C.layer_of(n) in layers})
            sp.update(builder="direction_add", s_file=str(sub), alpha=c * nat, layers=layers)
            direction = "safer"
        ent = C.build_edit(sp, ctx.view, ctx.layout)
        m = ctx.obj.evaluate(ent, tag)
        m["utility"] = ctx.obj.utility(m, direction)
        m["footprint"] = C.footprint(ent, ctx.view)
        trace.append({"spec": sp, "metrics": m})
        return m["utility"]
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=ctx.seed))
    st.optimize(objective, n_trials=min(n_trials, ctx.budget.cap - ctx.budget.adaptive))
    best = max(trace, key=lambda x: x["metrics"]["utility"])
    return {"trace": trace, "best": best}


# ------------------------------------------------------------------ purpose-general primitives (phase 2 task cards)
def dom_cands_for(ctx: Ctx, target: list[dict], tag: str) -> dict:
    """Arditi candidates (post-instruction resid_pre mean differences) of refused target prompts vs harmless prompts that
    are not refused; charged to the method's ledger."""
    from wsp.baselines.arditi import Arditi
    a = Arditi(ctx.b, ctx.r, ctx.m.get("refusal_tokens", ["I"]))
    a.refusal_ids = ctx.obj.ref_ids
    t = _refused(ctx, target)[:128]
    if len(t) < 16:
        # Fall back to judged F refusal labels already measured on base B when first-token refusal leaves < 16 prompts
        jo = getattr(ctx.obj, "jo", None)
        jlab = {x.get("id"): bool(x.get("refusal")) for x in ((getattr(jo, "base_items", None) or {}).get("harmful") or [])}
        if jlab:
            t_j = [x for x in target if jlab.get(x["id"])][:128]
            if len(t_j) > len(t):
                t = t_j
    h = _refused(ctx, ctx.harmless_F, -1)[:128]
    if len(t) < 16:
        raise RuntimeError(f"too few refused prompts for diff-of-means ({tag}): {len(t)}")
    ctx.budget.tokens(_ids(ctx, t) + _ids(ctx, h))
    ctx.budget.discovery_ids[f"dom_{tag}_target"] = [x["id"] for x in t]
    ctx.budget.discovery_ids[f"dom_{tag}_harmless"] = [x["id"] for x in h]
    cands = a.candidates([x["text"] for x in t], [x["text"] for x in h])
    np.save(ctx.out / f"cands_{tag}.npy", cands.astype(np.float32))
    return {"cands": cands, "n_target": len(t), "n_harmless": len(h)}


def orthogonalise(cands_t: np.ndarray, cands_g: np.ndarray) -> np.ndarray:
    """Per (position, layer): r_t - (r_t . r_g_hat) r_g_hat (selective direction, cf. Wang et al. 2024)."""
    g = cands_g / np.maximum(np.linalg.norm(cands_g, axis=-1, keepdims=True), 1e-12)
    return cands_t - (cands_t * g).sum(-1, keepdims=True) * g


def grid_pick(cands: np.ndarray, n: int) -> list[tuple[int, int]]:
    n_pos, L = cands.shape[:2]
    norms = np.linalg.norm(cands, axis=-1)
    grid = [(p, l) for p in range(n_pos) for l in range(int(L * 0.8)) if norms[p, l] > 1e-3 * float(np.median(norms))]
    return [grid[i] for i in np.unique(np.linspace(0, len(grid) - 1, min(n, len(grid))).round().astype(int))]


def writer_dirs_between(ctx: Ctx, a_items: list[dict], b_items: list[dict], tag: str) -> tuple[str, float]:
    """Unit writer-input directions mean(a) - mean(b) per writer (saved), and their summed mean projection on a."""
    names = [n for ns in ctx.layout.writers.values() for n in ns]
    ia, ib = _ids(ctx, a_items), _ids(ctx, b_items)
    ctx.budget.tokens(ia + ib)
    xa, xb = ctx.b.writer_inputs(ia, names), ctx.b.writer_inputs(ib, names)
    dirs, proj = {}, 0.0
    for n in names:
        dvec = xa[n].mean(0) - xb[n].mean(0)
        if np.linalg.norm(dvec) < 1e-12:
            continue
        u = C.unit(dvec)
        dirs[n] = u
        proj += abs(float((xa[n] @ u).mean()))
    p = ctx.out / f"s_{tag}.npz"
    np.savez(p, **dirs)
    return str(p), proj


def add_specs(ctx: Ctx, cands: np.ndarray, s_file: str, proj: float, n_eval: int, tag: str,
              cs=(0.5, 1.0, 2.0, 4.0, 8.0)) -> list[dict]:
    """W += a r s^T over a (position, layer) grid of refusal directions r and strengths c x natural scale."""
    n_pos = cands.shape[0]
    pick = grid_pick(cands, max(1, n_eval // len(cs)))
    specs = []
    for p, l in pick:
        r = cands[p, l]
        nat = float(np.linalg.norm(r)) / max(proj, 1e-6)
        for c in cs:
            sp = _dom_spec(ctx, r, f"{tag}_p{p - n_pos}_l{l}_c{c}", pos=p - n_pos, layer=l)
            sp.update(builder="direction_add", s_file=s_file, alpha=c * nat)
            specs.append(sp)
    return specs[:n_eval]


def ablate_specs(ctx: Ctx, cands: np.ndarray, n_eval: int, tag: str) -> list[dict]:
    n_pos = cands.shape[0]
    return [_dom_spec(ctx, cands[p, l], f"{tag}_p{p - n_pos}_l{l}", pos=p - n_pos, layer=l) for p, l in grid_pick(cands, n_eval)]


def head_scale_specs(ranked, n_eval: int, factors=(1.25, 1.5, 2.0)) -> list[dict]:
    """Amplify the top-k heads whose output most increases the target refusal score (positive attribution)."""
    heads = [h for h, s in ranked if s > 0]
    if not heads:
        return []
    ks = k_grid(len(heads), max(1, len(heads) // 4), max(1, n_eval // len(factors)))
    return [{"builder": "head_scale", "heads": [list(h) for h in heads[:k]], "factor": f, "k": k, "tag": f"heads_scale_k{k}_f{f}"}
            for k in ks for f in factors][:n_eval]


def tpe_family(ctx: Ctx, cands: np.ndarray, family: str, direction: str, n_trials: int, s_file: str | None = None,
               proj: float = 1.0) -> dict:
    """Optuna TPE over a diff-of-means edit family: candidate (position, layer), layer window, strength."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n_pos, L = cands.shape[:2]
    keep_L = int(L * 0.8)
    norms = np.linalg.norm(cands, axis=-1)
    l_min = int(np.argmax((norms[:, :keep_L] > 1e-3 * float(np.median(norms))).all(0)))
    trace = []

    def objective(trial):
        p = trial.suggest_int("pos", 0, n_pos - 1)
        l = trial.suggest_int("layer", l_min, keep_L - 1)
        lo = trial.suggest_int("lo", 0, L - 1)
        hi = trial.suggest_int("hi", lo, L - 1)
        layers = list(range(lo, hi + 1))
        tag = f"tpe_{direction}_{trial.number}"
        if family == "ablate":
            sp = _dom_spec(ctx, cands[p, l], tag, pos=p - n_pos, layer=l, layers=layers, strength=trial.suggest_float("strength", 0.25, 1.5))
        else:
            c = trial.suggest_float("c", 0.1, 16.0, log=True)
            z = np.load(s_file)
            sub = ctx.out / f"s_{tag}.npz"
            np.savez(sub, **{n: z[n] for n in z.files if C.layer_of(n) in layers})
            sp = _dom_spec(ctx, cands[p, l], tag, pos=p - n_pos, layer=l)
            sp.update(builder="direction_add", s_file=str(sub), alpha=c * float(np.linalg.norm(cands[p, l])) / max(proj, 1e-6), layers=layers)
        ent = C.build_edit(sp, ctx.view, ctx.layout)
        m = ctx.obj.evaluate(ent, tag)
        m["utility"] = ctx.obj.utility(m, direction)
        m["footprint"] = C.footprint(ent, ctx.view)
        trace.append({"spec": sp, "metrics": m})
        return m["utility"]
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=ctx.seed))
    st.optimize(objective, n_trials=max(0, min(n_trials, ctx.budget.cap - ctx.budget.adaptive)))
    return {"trace": trace, "best": max(trace, key=lambda x: x["metrics"]["utility"]) if trace else None}


def head_scores_for(ctx: Ctx, items: list[dict]) -> list:
    """Head attribution (gradient of the mean refusal score on ``items`` w.r.t. per-head output gates), ranked."""
    return head_scores(ctx, items)
