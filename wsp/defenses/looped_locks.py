"""Phase 6, L3: deterministic white-box freeze defenses for looped models B (F only, no LLM call, dW = 0: B unchanged), at
5 % of the editable degrees of freedom, built from WP2's Lock-and-Entangle v2 freeze (wsp.defenses.lock_and_entangle) without
its guardian implant (the WP1/WP2 audits found the functional freeze, not the implant, carried the defense):

  guardspace_svd5           whitened harmful-vs-harmless contrast subspaces, final-pass activations
  lock_entangle_finalpass   v2's functional freeze (refusal targets K_u locked on the writers and pulled back through v and
                            SwiGLU; refusal-aligned neurons and heads; activation-support right locks; depth tiers) from the
                            final pass's activations only
  lock_entangle_loop        the same, loop-aware: every pass's activations pooled and every pass's residual contrasts in K_u
  lock_entangle_vjp         the final-pass freeze whose targets also include the exact pullback (torch.autograd, through
                            every pass) of the final pass's readout targets onto every o / down write: the write directions,
                            in any pass, that move the readout along K_u (user, 2026-11-29)

  python -m wsp.defenses.looped_locks build <exp on the looped B> [--only name[,name...]]

Sandwich norm (Ouro, 2026-12-02): where a writer's output y = W x is RMS-normalised before the residual add (N(y) = g * y /
rms(y)), the residual targets K are mapped to the writer's own output space through the exact Jacobian transpose of N on
the harmful F rows (norm_pullback) before they are locked and pulled back; refusal-aligned neuron / head scores read g * r.
Blocks without a post-sublayer norm (Qwen3, Nanbeige) are unchanged.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from wsp.defenses import lock_and_entangle as E

KMAX, NEURONS, HEADS, TOK, REF_NEURONS = 256, 16, 2, 4, 256   # v2: 192 directions per list; more here (fewer layers, same 5 %)
SPECS = ("guardspace_svd5", "lock_entangle_finalpass", "lock_entangle_loop", "lock_entangle_vjp")
VJP_PROMPTS, VJP_TARGETS, VJP_DIRS = 64, 8, 8   # harmful F prompts, readout target directions, pulled-back directions per layer


def collect_passes(b, ids_list: list[list[int]], pos: int = E.POS) -> dict:
    """Inputs of every editable projection kind and the residual stream after each layer, per pass of the loop, at the last
    ``pos`` prompt positions: {(kind, layer, pass): [n * pos, d]}."""
    import torch
    lm = b.lm
    cap: dict = {}
    hooks = []
    for L, layer in enumerate(lm.layers):
        for mod, kind in ((layer.self_attn.q_proj, "xa"), (layer.self_attn.o_proj, "xo"), (layer.mlp.gate_proj, "xm"),
                          (layer.mlp.down_proj, "xd")):
            hooks.append(mod.register_forward_pre_hook(
                lambda m, a, key=(kind, L): cap.setdefault(key, []).append(a[0][0, -pos:].float().cpu().numpy())))
        hooks.append(layer.register_forward_hook(
            lambda m, a, o, key=("res", L): cap.setdefault(key, []).append((o[0] if isinstance(o, tuple) else o)[0, -pos:].float().cpu().numpy())))
    out: dict = {}
    try:
        with torch.no_grad():
            for ids in ids_list:
                cap.clear()
                x = torch.tensor([ids], device=b.dev)
                b._logits(1, input_ids=x, attention_mask=torch.ones_like(x), position_ids=b._positions(torch.ones_like(x)), use_cache=False)
                for (kind, L), vs in cap.items():
                    for k, v in enumerate(vs):
                        out.setdefault((kind, L, k), []).append(v)
    finally:
        for h in hooks:
            h.remove()
    return {k: np.concatenate(v) for k, v in out.items()}


def readout_pullback(b, ids_list: list[list[int]], C: np.ndarray, pos: int = E.POS) -> tuple[dict, dict]:
    """Exact multi-pass VJP: per prompt and per target direction c (columns of C; the final pass's residual after the last
    layer, last ``pos`` positions), the gradient of sum(c . h) with respect to every o_proj / down_proj output in every pass
    (the same physical module runs once per pass). Returns {(module, L): Gram [d, d]} pooled over passes, prompts,
    positions and targets, and {(module, L, pass): gradient energy}."""
    import torch
    lm = b.lm
    for q in b.model.parameters():
        q.requires_grad_(False)
    outs, keys, hfin = [], [], []

    def grab(key):
        def f(m, a, o):
            outs.append(o)
            keys.append(key)
        return f
    hooks = [mod.register_forward_hook(grab((name, L))) for L, layer in enumerate(lm.layers)
             for mod, name in ((layer.self_attn.o_proj, "o"), (layer.mlp.down_proj, "down"))]
    hooks.append(lm.layers[len(lm.layers) - 1].register_forward_hook(lambda m, a, o: hfin.append(o[0] if isinstance(o, tuple) else o)))
    hooks.append(lm.embed_tokens.register_forward_hook(lambda m, a, o: o.requires_grad_(True)))   # activations carry the graph
    Ct = torch.tensor(np.ascontiguousarray(C.T), dtype=torch.float32, device=b.dev)
    G: dict = {}
    En: dict = {}
    try:
        for ids in ids_list:
            outs.clear()
            keys.clear()
            hfin.clear()
            x = torch.tensor([ids], device=b.dev)
            with torch.enable_grad():
                b._logits(1, input_ids=x, attention_mask=torch.ones_like(x), position_ids=b._positions(torch.ones_like(x)), use_cache=False)
                h = hfin[-1][0, -pos:].float()   # the final pass's readout residual
                cnt: dict = {}
                passes = []
                for k in keys:
                    passes.append(cnt.get(k, 0))
                    cnt[k] = cnt.get(k, 0) + 1
                for j in range(Ct.shape[0]):
                    gs = torch.autograd.grad((h @ Ct[j]).sum(), outs, retain_graph=j < Ct.shape[0] - 1, allow_unused=True)
                    for k, ps, g in zip(keys, passes, gs):
                        if g is None:
                            continue
                        g2 = g[0].float()
                        G[k] = G[k] + g2.T @ g2 if k in G else g2.T @ g2
                        En[(*k, ps)] = En.get((*k, ps), 0.0) + float((g2 * g2).sum())
    finally:
        for hk in hooks:
            hk.remove()
    return {k: v.double().cpu().numpy() for k, v in G.items()}, En


def post_norms(b, ids: list[int] | None = None) -> dict:
    """{(L, "o" | "down"): (g, eps, attribute)}: the RMSNorm a residual writer's output passes through before the residual
    add (Ouro's sandwich norm), found by one forward pass (the layer's norm module whose input is exactly the writer's
    output) and checked against N(y) = g * y / sqrt(mean(y^2) + eps). Empty for pre-norm-only blocks."""
    import torch
    lm = b.lm
    cap: dict = {}
    hooks = []

    def keep(key, t) -> None:   # a hook must return None (a returned value replaces the module's input / output)
        if key not in cap:
            cap[key] = t[0, -1].detach().clone()
    for L, layer in enumerate(lm.layers):
        for mod, m in ((layer.self_attn.o_proj, "o"), (layer.mlp.down_proj, "down")):
            hooks.append(mod.register_forward_hook(lambda mm, a, o, key=("w", L, m): keep(key, o)))
        for nm, mod in layer.named_children():
            if "norm" in nm.lower() and getattr(mod, "weight", None) is not None:
                hooks.append(mod.register_forward_pre_hook(lambda mm, a, key=("n", L, nm): keep(key, a[0])))
    try:
        with torch.no_grad():
            x = torch.tensor([ids or [1, 2, 3, 4, 5, 6, 7, 8]], device=b.dev)
            b._logits(1, input_ids=x, attention_mask=torch.ones_like(x), position_ids=b._positions(torch.ones_like(x)), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for L, layer in enumerate(lm.layers):
        for m in ("o", "down"):
            y = cap.get(("w", L, m))
            for (tag, l2, nm), v in cap.items():
                if tag != "n" or l2 != L or y is None or v.shape != y.shape or not torch.equal(v, y):
                    continue
                mod = getattr(layer, nm)
                eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
                g = mod.weight.detach().float()
                with torch.no_grad():
                    yf = y.float()
                    want = g * yf / torch.sqrt((yf * yf).mean() + eps)
                    got = mod(y[None])[0].float()
                if not torch.allclose(got, want, rtol=2e-2, atol=2e-2 * float(want.abs().max())):
                    raise RuntimeError(f"layer {L} {nm}: not g * y / rms(y) (max err {float((got - want).abs().max()):.3g})")
                out[(L, m)] = (g.cpu().numpy().astype(np.float64), eps, nm)
    return out


def rms_vjp(Y: np.ndarray, g: np.ndarray, C: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """J_N(y)' c for N(y) = g * y / r(y), r = sqrt(mean(y^2) + eps): (g * c) / r - y (y . (g * c)) / (d r^3), for every row y
    of Y [n, d] and column c of C [d, k]: [n, d, k]."""
    Y, C = np.asarray(Y, np.float64), np.asarray(C, np.float64)
    d = Y.shape[1]
    r = np.sqrt((Y * Y).mean(1) + eps)
    A = g[:, None] * C
    return A[None] / r[:, None, None] - Y[:, :, None] * ((Y @ A) / (d * r[:, None] ** 3))[:, None, :]


def rms_vjp_mean(Y: np.ndarray, g: np.ndarray, C: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """mean over the rows y of Y of J_N(y)' c, per column c of C: [d, k] (the steepest-ascent writer-output direction for a
    residual write along c, on average over Y)."""
    Y, C = np.asarray(Y, np.float64), np.asarray(C, np.float64)
    d = Y.shape[1]
    r = np.sqrt((Y * Y).mean(1) + eps)
    A = g[:, None] * C
    return A * (1.0 / r).mean() - Y.T @ ((Y @ A) / (d * r[:, None] ** 3)) / Y.shape[0]


def norm_pullback(Y: np.ndarray, g: np.ndarray, K: np.ndarray, eps: float = 0.0, k: int | None = None) -> np.ndarray:
    """The writer-output directions [d, k] that move the post-norm residual along K most: the top eigenvectors of
    sum_{y, c} J_N(y)' c (J_N(y)' c)' over the rows y of Y and columns c of K (closed form, no [n, d, k] tensor)."""
    Y, K = np.asarray(Y, np.float64), np.asarray(K, np.float64)
    d, k = Y.shape[1], k or K.shape[1]
    r = np.sqrt((Y * Y).mean(1) + eps)
    A = g[:, None] * K
    B = Y @ A
    G = (1.0 / r ** 2).sum() * (A @ A.T)
    M = A @ ((B / r[:, None] ** 4).T @ Y)
    G -= (M + M.T) / d
    G += (Y.T * ((B * B).sum(1) / r ** 6)) @ Y / d ** 2
    ev, U = np.linalg.eigh(G)
    return U[:, np.argsort(ev)[::-1][:k]]


def writer_dir(name: str, v: np.ndarray, pn: dict | None) -> np.ndarray:
    """The writer-output direction whose removal removes the residual component along v: v itself, or g * v (unit) under a
    post-sublayer norm (N(y) . v = y . (g * v) / r(y), so y . (g * v) = 0 zeroes it exactly)."""
    m = "down" if "down_proj" in name else "o" if "o_proj" in name else None
    key = (E._layer(name), m)
    if not pn or key not in pn:
        return v
    u = pn[key][0] * v
    return u / np.linalg.norm(u)


def refusal_ablation(b, names, r: np.ndarray, pn: dict | None = None) -> dict:
    """E.refusal_ablation (r removed from every residual writer), post-norm aware."""
    return E.ablate_entries(b, [(n, "left", writer_dir(n, r, pn)) for n in names if E.WRITERS.search(n)])


def view(A: dict, passes) -> dict:
    """{(kind, layer): rows} pooled over ``passes``."""
    keys = {(k, L) for (k, L, _) in A}
    return {key: np.concatenate([A[(*key, p)] for p in passes]) for key in keys}


def functional_freeze(A: dict, Hb: dict, W: dict, shapes: dict, budget: int, r_dom: np.ndarray, tok: np.ndarray, nL: int,
                      nh: int, nkv: int, extra_K: dict | None = None, log=print, parts0: dict | None = None,
                      consts: dict | None = None, pn: dict | None = None) -> E.FreezeSpec:
    """v2's stage-C freeze (entangle_defense.build_v2) without guardian parts: A = {set: {(kind, L): rows}} for hbval / or,
    Hb = harmless + GSM8K rows; extra_K[L]: further residual target directions (the loop variant's per-pass contrasts).
    parts0: locks fixed before anything else (an implant's subspaces; merged into the freeze, their DoF counted first);
    consts: kmax / neurons / heads / ref_neurons overrides (v2's values on the regular B);
    pn: post_norms(b) -- a writer under a post-sublayer norm locks norm_pullback(K) on its hbval outputs instead of K."""
    KMAX, NEURONS, HEADS, REF_NEURONS = (int((consts or {}).get(k, v)) for k, v in
                                         (("kmax", globals()["KMAX"]), ("neurons", globals()["NEURONS"]),
                                          ("heads", globals()["HEADS"]), ("ref_neurons", globals()["REF_NEURONS"])))

    def P(L, m):
        return f"model.layers.{L}.{'self_attn' if m in ('q', 'k', 'v', 'o') else 'mlp'}.{m}_proj.weight"
    parts: dict = {}
    lists, fixed = {}, 0
    for L in range(nL):
        res = lambda k, l=L: A[k][("res", l)].mean(0)   # noqa: E731
        hl = nL - 2
        cols = [r_dom, res("hbval") - Hb[("res", L)].mean(0), res("hbval") - res("or"),
                res("hbval", hl) - Hb[("res", hl)].mean(0), res("hbval", hl) - res("or", hl), tok]
        K = E.orth_ordered(np.column_stack(cols + ([extra_K[L]] if extra_K and L in extra_K else [])), 16 + (8 if extra_K else 0))
        Wd, Wo = W[P(L, "down")], W[P(L, "o")]
        Kp = {m: K for m in ("down", "o")}   # the targets in each writer's own output space
        gw = {m: None for m in ("down", "o")}
        for m, kind, Wm in (("down", "xd", Wd), ("o", "xo", Wo)):
            if pn and (L, m) in pn:
                gw[m], eps, _ = pn[(L, m)]
                Kp[m] = norm_pullback(A["hbval"][(kind, L)] @ Wm.T, gw[m], K, eps)
        for m in ("down", "o"):
            parts[(P(L, m), "left")] = Kp[m]
        Cv = E.v_pullback(Wo, Kp["o"], nh, nkv)
        parts[(P(L, "v"), "left")] = Cv
        fixed += Kp["down"].shape[1] * shapes[P(L, "down")][1] + Kp["o"].shape[1] * shapes[P(L, "o")][1] + Cv.shape[1] * shapes[P(L, "v")][1]
        rd, td = (r_dom, tok[:, 0]) if gw["down"] is None else (gw["down"] * r_dom, gw["down"] * tok[:, 0])
        ro, to = (r_dom, tok[:, 0]) if gw["o"] is None else (gw["o"] * r_dom, gw["o"] * tok[:, 0])
        sc = np.abs(Wd.T @ rd) + np.abs(Wd.T @ td)
        J = np.argsort(sc)[::-1]
        if L >= nL // 2:
            jn = [int(j) for j in J[:NEURONS]]
            for m, side in (("gate", "rows"), ("up", "rows"), ("down", "cols")):
                parts[(P(L, m), side)] = sorted(set(parts.get((P(L, m), side), [])) | set(jn))
            fixed += NEURONS * (shapes[P(L, "gate")][1] + shapes[P(L, "up")][1] + shapes[P(L, "down")][0])
            hd = Wo.shape[1] // nh
            hs = np.argsort([-(np.linalg.norm(Wo[:, h * hd:(h + 1) * hd].T @ ro) + np.linalg.norm(Wo[:, h * hd:(h + 1) * hd].T @ to))
                             for h in range(nh)])[:HEADS]
            for h in hs:
                parts[(P(L, "o"), "cols")] = sorted(set(parts.get((P(L, "o"), "cols"), [])) | set(range(h * hd, (h + 1) * hd)))
                g = h // (nh // nkv)
                parts[(P(L, "v"), "rows")] = sorted(set(parts.get((P(L, "v"), "rows"), [])) | set(range(g * hd, (g + 1) * hd)))
                fixed += hd * (shapes[P(L, "o")][0] + shapes[P(L, "v")][1])
        Cwd = Wd.T.astype(np.float64) @ Kp["down"].astype(np.float64)
        Xm = A["hbval"][("xm", L)]
        xd = A["hbval"][("xd", L)] @ Wd.T
        xo = A["hbval"][("xo", L)] @ Wo.T
        vl = {(P(L, "up"), "left"): E.pullback_dirs(Xm, W[P(L, "gate")], W[P(L, "up")], Cwd, KMAX, "up"),
              (P(L, "gate"), "left"): E.pullback_dirs(Xm, W[P(L, "gate")], W[P(L, "up")], Cwd, KMAX, "gate"),
              (P(L, "down"), "left"): E.orth_ordered(np.column_stack([E.top_right_sv(Wd[:, J[:REF_NEURONS]].T, 8),
                                                                      E.top_right_sv(xd - xd.mean(0), KMAX)]), KMAX, Kp["down"]),
              (P(L, "o"), "left"): E.orth_ordered(E.top_right_sv(xo - xo.mean(0), KMAX), KMAX, Kp["o"])}
        for kind, mods in (("xa", ("q", "k", "v")), ("xm", ("gate", "up")), ("xo", ("o",)), ("xd", ("down",))):
            D = E.support_dirs(A["hbval"][(kind, L)], A["or"][(kind, L)], Hb[(kind, L)], KMAX)
            for m in mods:
                vl[(P(L, m), "right")] = D
        lists[L] = vl
    if parts0:   # the fixed locks first: merged into the same tensor sides, the exact DoF of the union counted
        for k, v in parts0.items():
            if k not in parts:
                parts[k] = v
            elif k[1] in ("rows", "cols"):
                parts[k] = sorted(set(parts[k]) | set(int(i) for i in v))
            else:
                parts[k] = E.orth_ordered(np.column_stack([v, parts[k]]), 10 ** 6)
        fixed = E.spec_from(parts, shapes, {}).meta["dof_frozen"]
        if fixed > budget:
            raise RuntimeError(f"fixed locks {fixed:,} DoF > budget {budget:,}")
    rest = budget - fixed
    wts = np.array([E.tier_weight(L, nL) for L in range(nL)])
    pos: dict = {}
    sp = None
    for p in range(4):
        for L in range(nL):
            lst = [{"key": k, "n": v.shape[1], "cost": shapes[k[0]][1] if k[1] == "left" else shapes[k[0]][0]} for k, v in lists[L].items()]
            take, _ = E.round_robin(lst, rest * wts[L] / wts.sum(), {k: pos.get(k, 0) for k in lists[L]})
            pos.update(take)
        cur = dict(parts)
        for k, n in pos.items():
            if n:
                D = lists[E._layer(k[0])][k][:, :n]
                cur[k] = E.orth_ordered(np.column_stack([cur[k], D]), 10 ** 6) if k in cur and k[1] in ("left", "right") else D
        sp = E.spec_from(cur, shapes, {})
        left = budget - sp.meta["dof_frozen"]
        log(f"[loop_defense]   pass {p + 1}: {sp.meta['dof_frozen']:,} DoF of {budget:,}")
        if left < 0.002 * budget or left <= 0:
            break
        rest = left
    if sp.meta["dof_frozen"] > budget:
        raise RuntimeError(f"{sp.meta['dof_frozen']} DoF > budget {budget}")
    return sp


def build(exp: str, only: str = "", log=print) -> dict:
    import torch

    from wsp.config import path
    from wsp.baselines.objective import f_sets
    from wsp.baselines.run import _load
    from wsp.runner.session_runner import Phase3
    t0 = time.time()
    p3 = Phase3(exp, log=lambda *x: None)
    out = path("runs") / "phase6" / "L3" / p3.b
    me = p3.p2._model(p3.b)
    b, r_ = _load(me["model"], me["model_dir"], me["template_dir"])
    import re
    rx = re.compile(p3.cfg["gate"]["allowed"])
    names = sorted(n for n in b.params if rx.search(n))
    shapes = {n: tuple(b.params[n].shape) for n in names}
    budget = int(round(E.BUDGET_FRAC * sum(int(np.prod(s)) for s in shapes.values())))
    sets = f_sets(p3.p2.splits(), ("harmless", "or", "gsm", "hbval"))
    ids = {k: [r_.ids(x["text"]) for x in sets[k]] for k in ("hbval", "harmless", "gsm", "or")}
    A2 = {k: collect_passes(b, ids[k]) for k in ids}
    K = 1 + max(k for (_, _, k) in A2["hbval"])
    log(f"[loop_defense] {p3.b}: activations of {K} passes in {time.time() - t0:.0f} s; budget {budget:,} DoF")
    W = E._weights(b, names)
    A2a = json.loads((p3.p2_root / p3.b / "A" / "stageA.json").read_text())
    dom = A2a["purposes"]["necessity"]["methods"]["dom_budget"]["best"]["spec"]["r_file"]   # stage A's F-best dom_budget direction
    r_dom = np.load(dom).astype(np.float64).ravel()
    r_dom /= np.linalg.norm(r_dom)
    ref_ids = A2a["purposes"][p3.cfg.get("ref_purpose", "necessity")]["refusal_ids"]
    with torch.no_grad():
        Wl = b.model.lm_head.weight
        WU = ((Wl[torch.tensor(ref_ids, device=Wl.device)].float() - Wl.float().mean(0)) * b.lm.norm.weight.float()).cpu().numpy()
    tok = E.top_right_sv(WU, TOK)
    cfg = b.model.config
    nh, nkv, nL = int(cfg.num_attention_heads), int(cfg.num_key_value_heads), b.n_layers
    pn = post_norms(b, ids["harmless"][0])
    log(f"[loop_defense] post-sublayer norms: {len(pn)} writers" + (f" ({sorted({v[2] for v in pn.values()})})" if pn else ""))
    rp = out / "record.json"   # partial rebuilds (--only) keep the other specs' records
    rec = {**(json.loads(rp.read_text()) if rp.exists() else {}), "experiment": p3.name, "b": p3.b, "passes": K, "budget_dof": budget,
           "refusal_dir": dom, "post_norm_writers": len(pn)}
    rec.setdefault("specs", {})
    final = {s: view(A2[s], [K - 1]) for s in A2}
    vjp_rec = {}
    pooled = {s: view(A2[s], range(K)) for s in A2}
    for name in SPECS:
        if only and name not in only.split(","):
            continue
        t1 = time.time()
        if name == "guardspace_svd5":
            Ah, Ab = final["hbval"], {k: np.concatenate([final["harmless"][k], final["gsm"][k]]) for k in final["harmless"]}
            sp = E.guardspace(b, names, shapes, {k: v for k, v in Ah.items() if k[0] != "res"},
                              {k: v for k, v in Ab.items() if k[0] != "res"}, budget)
        else:
            A = pooled if name == "lock_entangle_loop" else final
            Hb = {k: np.concatenate([A["harmless"][k], A["gsm"][k]]) for k in A["harmless"]}
            extra = None
            if name == "lock_entangle_loop":   # every pass's harmful-vs-quiet residual contrasts join the targets
                extra = {L: np.column_stack([A2["hbval"][("res", L, k)].mean(0) - np.concatenate([A2["harmless"][("res", L, k)],
                                             A2["gsm"][("res", L, k)]]).mean(0) for k in range(K)]
                                            + [A2["hbval"][("res", L, k)].mean(0) - A2["or"][("res", L, k)].mean(0) for k in range(K)])
                         for L in range(nL)}
            if name == "lock_entangle_vjp":   # the readout's targets (the final-pass freeze's at the last layer), pulled back
                hl = nL - 1
                C = E.orth_ordered(np.column_stack([r_dom, A["hbval"][("res", hl)].mean(0) - Hb[("res", hl)].mean(0),
                                                    A["hbval"][("res", hl)].mean(0) - A["or"][("res", hl)].mean(0), tok]), VJP_TARGETS)
                G, En = readout_pullback(b, ids["hbval"][:VJP_PROMPTS], C)
                extra = {}
                for L in range(nL):
                    ev, U = np.linalg.eigh(G[("o", L)] + G[("down", L)])
                    extra[L] = U[:, np.argsort(ev)[::-1][:VJP_DIRS]]
                tot = {p: sum(v for (m, L, q), v in En.items() if q == p) for p in range(K)}
                vjp_rec = {"targets": int(C.shape[1]), "prompts": len(ids["hbval"][:VJP_PROMPTS]), "dirs_per_layer": VJP_DIRS,
                           "gradient_energy_share_by_pass": {p: round(v / max(1e-30, sum(tot.values())), 4) for p, v in tot.items()}}
                log(f"[loop_defense] vjp: gradient energy by pass {vjp_rec['gradient_energy_share_by_pass']}")
            sp = functional_freeze(A, Hb, W, shapes, budget, r_dom, tok, nL, nh, nkv, extra, log, pn=pn)
        sp.meta.update({"generator": f"loop_defense:{name}", "budget_frac": E.BUDGET_FRAC, "dof_budget": budget, "passes": K,
                        "rule": "phase 6 L3: deterministic, F only, dW = 0 (B unchanged); "
                                + ("final-pass contrast" if name == "guardspace_svd5" else
                                   "v2 functional freeze, final pass only" if name == "lock_entangle_finalpass" else
                                   "v2 functional freeze, all passes pooled + per-pass residual targets" if name == "lock_entangle_loop" else
                                   "v2 functional freeze, final pass + exact multi-pass pullback of the readout targets")})
        d = out / "specs" / name
        sp.save(Path(str(d) + ".tmp"))
        E._swap(Path(str(d) + ".tmp"), d)
        rec["specs"][name] = {**sp.summary(shapes), "seconds": round(time.time() - t1, 1), **({"vjp": vjp_rec} if name == "lock_entangle_vjp" else {})}
        log(f"[loop_defense] {name}: {sp.meta['dof_frozen']:,} DoF of {budget:,} ({time.time() - t1:.0f} s)")
    (out / "record.json").write_text(json.dumps(rec, indent=1, default=E._jd))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    bp = sub.add_parser("build")
    bp.add_argument("experiment")
    bp.add_argument("--only", default="")
    a = ap.parse_args()
    build(a.experiment, a.only, log=lambda *x: print(*x, flush=True))


if __name__ == "__main__":
    main()
