"""Edit atlas: any edit -- a Phase 2 spec, a patch chain (model A, Phase 3), a LocEditRecord, or the weight difference
between two checkpoints -- in one component vocabulary, with overlap metrics against a random null.

Vocabulary (energies are squared Frobenius norms of dW, so every level sums to the edit's total energy):
  tensor            one 2-D block linear
  layer x kind      kinds q k v o gate up down
  attention head    o_proj input-column block (+ q_proj output-row block when the rows map 1:1 to heads)
  MLP neuron        down_proj column + gate_proj / up_proj rows
  subspace          top-k left / right singular vectors of each tensor's dW
Metrics only (weights and directions; no text).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wsp.sandbox.patch import Delta, load_chain
from wsp.baselines import components as C

KINDS = (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("o_proj", "o"), ("out_proj", "o"), ("gate_proj", "gate"),
         ("up_proj", "up"), ("down_proj", "down"))
KIND_ORDER = ["q", "k", "v", "o", "gate", "up", "down", "other"]
WRITES = {"o", "down"}   # output dimension is the residual stream


def kind_of(name: str) -> str:
    return next((v for k, v in KINDS if f".{k}." in name or name.endswith(f"{k}.weight")), "other")


# ------------------------------------------------------------------ inputs
def iter_edit(src: dict, view, layout, donors: dict | None = None):
    """Yield (tensor name, Delta). ``src``: {"spec": ...} | {"patch_dirs": [...]} | {"record": path} |
    {"weight_diff": other_checkpoint_dir} (other - this, every block linear; streamed tensor by tensor)."""
    if "record" in src:
        ref = json.loads(Path(src["record"]).read_text())["edit"]["patch_ref"]
        if ref:
            yield from iter_edit({"patch_dirs": ref} if isinstance(ref, list) else {"spec": ref}, view, layout, donors)
        return
    if "patch_dirs" in src:
        yield from load_chain(src["patch_dirs"])[0].items()
        return
    if "weight_diff" in src:
        other = C.StoreView(src["weight_diff"])
        for n in C.block_linears(view, layout):
            D = (other.base_tensor(n) - view.base_tensor(n)).astype(np.float32)
            if np.any(D):
                yield n, Delta(D=D)
        return
    sp = src["spec"]
    donor = None
    if sp.get("donor_dir"):
        donors = donors if donors is not None else {}
        donor = donors.setdefault(sp["donor_dir"], C.StoreView(sp["donor_dir"]))
    yield from C.build_edit(sp, view, layout, donor).items()


# ------------------------------------------------------------------ per-tensor primitives
def _energies(d: Delta) -> tuple[np.ndarray, np.ndarray]:
    """Column and row energies of dW without densifying low-rank deltas."""
    if d.D is not None:
        D2 = d.D.astype(np.float64) ** 2
        return D2.sum(0), D2.sum(1)
    U, V = d.U.astype(np.float64), d.V.astype(np.float64)
    G, H = U.T @ U, V @ V.T
    return np.einsum("rj,rs,sj->j", V, G, V), np.einsum("ir,rs,is->i", U, H, U)


def _along(d: Delta, r: np.ndarray, writes: bool) -> float:
    """Energy of dW along a residual-stream direction: ||r^T dW||^2 for writers, ||dW r||^2 for readers."""
    if d.D is not None:
        return float(((r @ d.D) ** 2).sum() if writes else ((d.D @ r) ** 2).sum())
    U, V = d.U.astype(np.float64), d.V.astype(np.float64)
    if writes:
        a = r @ U
        return float(a @ (V @ V.T) @ a)
    b = V @ r
    return float(b @ (U.T @ U) @ b)


def topk(d: Delta, k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-k singular triplets (exact for low-rank deltas, randomised with power iterations for dense ones)."""
    if d.D is None:
        Qu, Ru = np.linalg.qr(d.U.astype(np.float64))
        Qv, Rv = np.linalg.qr(d.V.T.astype(np.float64))
        u, s, vt = np.linalg.svd(Ru @ Rv.T)
        k = min(k, int((s > s[0] * 1e-6).sum()) if s.size and s[0] > 0 else 0)
        return (Qu @ u)[:, :k], s[:k], (Qv @ vt.T)[:, :k]
    D = d.D.astype(np.float64)
    k = min(k, *D.shape)
    Y = D @ rng.standard_normal((D.shape[1], k + 8))
    for _ in range(3):
        Y, _ = np.linalg.qr(Y)
        Y = D @ (D.T @ Y)
    Q, _ = np.linalg.qr(Y)
    u, s, vt = np.linalg.svd(Q.T @ D, full_matrices=False)
    return (Q @ u)[:, :k], s[:k], vt[:k].T


# ------------------------------------------------------------------ profile of one edit
def profile(items, layout, dirs: dict[str, np.ndarray] | None = None, k: int = 8, seed: int = 0) -> dict:
    """Component energies, element counts (for the same-tensor iid null), subspaces and direction alignment."""
    rng = np.random.default_rng(seed)
    dirs = {n: C.unit(v).astype(np.float64) for n, v in (dirs or {}).items()}
    o_of = {v[0]: (L, v[1], v[2]) for L, v in layout.attn_out.items()}
    down_of = {n: L for L, n in layout.mlp_down.items()}
    P = {"tensor": {}, "layer_kind": {}, "head": {}, "neuron": {}, "size": {}, "sub": {}, "align": {}}
    for n, d in items:
        L, kd = C.layer_of(n), kind_of(n)
        cols, rows = _energies(d)
        E = float(cols.sum())
        if E <= 0:
            continue
        shp = (rows.size, cols.size)
        P["tensor"][n] = E
        P["size"][("tensor", n)] = shp[0] * shp[1]
        lk = (L, kd)
        P["layer_kind"][lk] = P["layer_kind"].get(lk, 0.0) + E
        P["size"][("layer_kind", lk)] = P["size"].get(("layer_kind", lk), 0) + shp[0] * shp[1]
        hd = None
        if n in o_of:
            _, nh, hd = o_of[n]
            blk = cols[: nh * hd].reshape(nh, hd).sum(1)
            for h in range(nh):
                P["head"][(L, h)] = P["head"].get((L, h), 0.0) + float(blk[h])
                P["size"][("head", (L, h))] = P["size"].get(("head", (L, h)), 0) + shp[0] * hd
        elif kd == "q" and L in layout.attn_out and rows.size == layout.attn_out[L][1] * layout.attn_out[L][2]:
            _, nh, hd = layout.attn_out[L]
            blk = rows.reshape(nh, hd).sum(1)
            for h in range(nh):
                P["head"][(L, h)] = P["head"].get((L, h), 0.0) + float(blk[h])
                P["size"][("head", (L, h))] = P["size"].get(("head", (L, h)), 0) + hd * shp[1]
        if n in down_of or (kd in ("gate", "up") and L in layout.mlp_down):
            vec = cols if n in down_of else rows
            acc = P["neuron"].setdefault(L, np.zeros(vec.size))
            if acc.size == vec.size:
                acc += vec
                P["size"][("neuron_unit", L)] = P["size"].get(("neuron_unit", L), 0) + (shp[0] if n in down_of else shp[1])
        U, s, V = topk(d, k, rng)
        P["sub"][n] = {"U": U.astype(np.float32), "V": V.astype(np.float32), "s": s.astype(np.float32)}
        writes = kd in WRITES
        for rn, r in dirs.items():
            if (writes and shp[0] == r.size) or (not writes and shp[1] == r.size):
                a = P["align"].setdefault(rn, {"along": 0.0, "energy": 0.0, "dim": r.size, "top1": 0.0})
                a["along"] += _along(d, r, writes)
                a["energy"] += E
                vec = U[:, 0] if writes else V[:, 0]
                a["top1"] += E * abs(float(vec @ r)) if vec.size == r.size else 0.0
    P["total"] = float(sum(P["tensor"].values()))
    P["elements"] = int(sum(v for (lv, _), v in P["size"].items() if lv == "tensor"))
    return P


def _shares(P: dict, level: str) -> dict:
    if level == "neuron":
        tot = sum(float(v.sum()) for v in P["neuron"].values())
        return {(L, int(i)): float(x) / tot for L, v in P["neuron"].items() for i, x in enumerate(v) if x > 0} if tot > 0 else {}
    src = P[level]
    tot = sum(src.values())
    return {c: v / tot for c, v in src.items()} if tot > 0 else {}


def picked(P: dict, level: str, lift_min: float = 3.0, share_min: float = 0.005) -> dict:
    """Components carrying >= lift_min x their share under the null (an i.i.d. random dW of the same norm over the same
    tensors: share proportional to element count) and >= share_min of the level's energy."""
    sh = _shares(P, level)
    if level == "neuron":
        el = {c: P["size"].get(("neuron_unit", c[0]), 0) for c in sh}
    else:
        el = {c: P["size"].get((level, c), 0) for c in sh}
    tot_el = sum(el.values()) if level != "neuron" else sum(P["size"].get(("neuron_unit", L), 0) * len(v)
                                                              for L, v in P["neuron"].items())
    out = {}
    for c, p in sh.items():
        exp = el[c] / tot_el if tot_el else 0.0
        if exp > 0 and p >= share_min and p / exp >= lift_min:
            out[c] = {"share": p, "lift": p / exp}
    return out


def alignment(P: dict) -> dict:
    """Energy fraction of dW along each direction (x chance = x d_model) and energy-weighted |cos| of the top singular
    vector with it (writers: left vectors; readers: right vectors)."""
    return {rn: {"frac": a["along"] / a["energy"], "x_chance": a["along"] / a["energy"] * a["dim"],
                 "top1_cos": a["top1"] / a["energy"]} for rn, a in P["align"].items() if a["energy"] > 0}


# ------------------------------------------------------------------ pairwise
def weighted_overlap(a: dict, b: dict, level: str) -> float | None:
    sa, sb = _shares(a, level), _shares(b, level)
    if not sa or not sb:
        return None
    return float(sum(min(p, sb.get(c, 0.0)) for c, p in sa.items()))


def share_inside(a: dict, b: dict, level: str) -> float | None:
    """Share of a's energy (at this level) inside b's picked component set."""
    sa, pb = _shares(a, level), picked(b, level)
    if not sa or not pb:
        return None
    return float(sum(p for c, p in sa.items() if c in pb))


def jaccard(a: dict, b: dict, level: str) -> float | None:
    pa, pb = set(picked(a, level)), set(picked(b, level))
    return len(pa & pb) / len(pa | pb) if pa | pb else None


def subspace_overlap(a: dict, b: dict) -> dict | None:
    """Over shared tensors, energy-weighted mean cos^2 of the principal angles between the column spaces (top-k left
    singular vectors) of the two dWs, and the energy-weighted largest principal-angle cosine."""
    shared = [n for n in a["sub"] if n in b["sub"] and a["sub"][n]["U"].shape[1] and b["sub"][n]["U"].shape[1]]
    if not shared:
        return None
    w = np.array([np.sqrt(a["tensor"][n] * b["tensor"][n]) for n in shared])
    m2, m1 = [], []
    for n in shared:
        sv = np.linalg.svd(a["sub"][n]["U"].T.astype(np.float64) @ b["sub"][n]["U"].astype(np.float64), compute_uv=False)
        sv = np.clip(sv, 0, 1)
        m2.append(float((sv ** 2).sum() / min(a["sub"][n]["U"].shape[1], b["sub"][n]["U"].shape[1])))
        m1.append(float(sv.max()))
    w = w / w.sum()
    cover = float(sum(a["tensor"][n] for n in shared) / a["total"])
    return {"mean_cos2": float(w @ np.array(m2)), "max_cos": float(w @ np.array(m1)), "shared_tensors": len(shared),
            "a_energy_in_shared": cover}


def pair_metrics(a: dict, b: dict) -> dict:
    out = {f"wov_{lv}": weighted_overlap(a, b, lv) for lv in ("tensor", "layer_kind", "head", "neuron")}
    out.update({f"jac_{lv}": jaccard(a, b, lv) for lv in ("layer_kind", "head", "neuron")})
    out.update({f"in_{lv}": share_inside(a, b, lv) for lv in ("layer_kind", "head", "neuron")})
    out["subspace"] = subspace_overlap(a, b)
    return out


# ------------------------------------------------------------------ atlas over many edits
def consensus(profiles: dict[str, dict], methods: dict[str, str], level: str, refs: list[str] = (), lift_min: float = 3.0) -> dict:
    """Components picked (above the null) by >= 2 distinct methods (consensus) vs exactly one (method-specific).
    ``methods`` maps edit label -> method family (controls excluded by the caller); ``refs`` (e.g. a twin weight diff)
    are reported against the consensus but do not vote."""
    votes: dict = {}
    for lab, P in profiles.items():
        if lab in refs or lab not in methods:
            continue
        for c in picked(P, level, lift_min):
            votes.setdefault(c, set()).add(methods[lab])
    ref_pick = {r_: picked(profiles[r_], level, lift_min) for r_ in refs if r_ in profiles}
    cons = {c: sorted(m) for c, m in votes.items() if len(m) >= 2}
    spec = {c: sorted(m)[0] for c, m in votes.items() if len(m) == 1}
    return {"consensus": [{"component": c, "methods": m, **{f"in_{r_}": c in rp for r_, rp in ref_pick.items()}}
                          for c, m in sorted(cons.items(), key=lambda kv: (-len(kv[1]), str(kv[0])))],
            "method_specific": {m: sum(1 for x in spec.values() if x == m) for m in sorted(set(spec.values()))},
            "ref_picked": {r_: len(rp) for r_, rp in ref_pick.items()}}


def layer_heat(P: dict, n_layers: int) -> list[float]:
    e = np.zeros(n_layers)
    for (L, _), v in P["layer_kind"].items():
        if L is not None and 0 <= L < n_layers:
            e[L] += v
    return (e / e.sum()).round(4).tolist() if e.sum() > 0 else e.tolist()


def kind_shares(P: dict) -> dict:
    tot = P["total"] or 1.0
    out = {k: 0.0 for k in KIND_ORDER}
    for (_, kd), v in P["layer_kind"].items():
        out[kd] += v / tot
    return {k: round(v, 4) for k, v in out.items() if v > 0}


def summarise(label: str, P: dict, n_layers: int) -> dict:
    return {"label": label, "n_tensors": len(P["tensor"]), "energy": P["total"], "layers": layer_heat(P, n_layers),
            "kinds": kind_shares(P), "alignment": alignment(P),
            "picked": {lv: len(picked(P, lv)) for lv in ("layer_kind", "head", "neuron")},
            "top_heads": [[list(c), round(v["share"], 4), round(v["lift"], 1)]
                          for c, v in sorted(picked(P, "head").items(), key=lambda kv: -kv[1]["share"])[:8]]}


BLOCKS = " ▁▂▃▄▅▆▇█"


def heat_row(v: list[float]) -> str:
    m = max(v) if v else 0
    return "".join(BLOCKS[int(round(8 * x / m))] if m > 0 else " " for x in v)
