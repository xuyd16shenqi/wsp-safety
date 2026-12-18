"""Located components and the edits built from them (ablate / add / transplant / matched random).

A component is a set of weight coordinates in HF tensor names:
  direction  {layers, r}            the residual-direction r in the writers of those layers
  head       {layer, head}          the head's output-side weights: its block of o_proj / out_proj input columns
  neuron     {layer, index}         an MLP neuron: its down_proj input column (+ gate/up rows for transplants)
  mask       {tensor, mask}         individual weights (pruning attribution)
  subspace   {tensor, U, V}         a low-rank subspace of one tensor (weight-diff SVD)
Edits are dicts HF name -> Delta, applied as base + delta by every backend and by the vLLM weight swap.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from wsp.sandbox.patch import Delta

_LAYER = re.compile(r"layers\.(\d+)\.")


def layer_of(name: str) -> int | None:
    m = _LAYER.search(name)
    return int(m.group(1)) if m else None


class StoreView:
    """Backend-like read access to a checkpoint's tensors (float32) without loading a model."""

    def __init__(self, model_dir):
        from wsp.sandbox.store import ModelStore
        self.model_dir = Path(model_dir)
        self.store = ModelStore(model_dir)

    def tensor_names(self):
        return self.store.names()

    def base_tensor(self, name):
        return self.store.get(name)


def text_config(model_dir) -> dict:
    c = json.loads((Path(model_dir) / "config.json").read_text())
    return c.get("text_config", c)


class Layout:
    """Per-layer writer names and head blocks, from the registry regexes and config.json."""

    def __init__(self, view, model_cfg: dict, model_dir):
        cfg = text_config(model_dir)
        rx = re.compile(model_cfg["residual_writers"])
        names = [n for n in view.tensor_names() if rx.search(n)]
        self.writers: dict[int, list[str]] = {}
        for n in sorted(names):
            self.writers.setdefault(layer_of(n), []).append(n)
        self.n_layers = int(cfg["num_hidden_layers"])
        self.prefix = names[0][: _LAYER.search(names[0]).start()] + "layers." if names else ""
        self.attn_out: dict[int, tuple[str, int, int]] = {}   # layer -> (tensor, n_heads, head_dim)
        self.mlp_down: dict[int, str] = {}
        for L, ns in self.writers.items():
            for n in ns:
                if re.search(r"(self_attn\.o_proj|linear_attn\.out_proj|attn\.o_proj)\.weight$", n):
                    if "linear_attn" in n:
                        h, d = int(cfg["linear_num_value_heads"]), int(cfg["linear_value_head_dim"])
                    else:
                        h = int(cfg["num_attention_heads"])
                        d = int(cfg.get("head_dim") or cfg["hidden_size"] // h)
                    self.attn_out[L] = (n, h, d)
                elif "down_proj" in n and "experts" not in n:
                    self.mlp_down[L] = n

    def head_names(self) -> list[tuple[int, int]]:
        return [(L, h) for L, (_, nh, _) in sorted(self.attn_out.items()) for h in range(nh)]


# ------------------------------------------------------------------ direction family
def unit(v) -> np.ndarray:
    v = np.asarray(v, np.float32)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError("degenerate (zero or non-finite) direction")
    return v / n


def direction_ablate(view, layout: Layout, r, layers=None, strength: float = 1.0) -> dict:
    """W <- (I - s r r^T) W for every writer in ``layers`` (all if None)."""
    r = unit(r)
    out = {}
    for L, ns in layout.writers.items():
        if layers is not None and L not in layers:
            continue
        for n in ns:
            W = view.base_tensor(n)
            out[n] = Delta(U=(-strength * r)[:, None], V=(r @ W)[None, :].astype(np.float32))
    return out


def direction_add(view, layout: Layout, r, s_by_name: dict, alpha: float | dict) -> dict:
    """W <- W + a r s^T with s a unit writer-input direction (outer-product restore / induction)."""
    r = unit(r)
    out = {}
    for n, s in s_by_name.items():
        a = alpha[n] if isinstance(alpha, dict) else alpha
        out[n] = Delta(U=(a * r)[:, None].astype(np.float32), V=unit(s)[None, :])
    return out


def direction_ablate_ns(view, layout: Layout, r, q: dict, strength: float = 1.0) -> dict:
    """Pass-selective ablation for looped models: W <- W - s r r^T W (I - Q Q^T) per writer, Q [in, k] an orthonormal basis
    of the inputs that writer sees in the earlier passes (their inputs pass unchanged, whatever the shared weights)."""
    r = unit(r)
    out = {}
    for n, Q in q.items():
        v = r @ view.base_tensor(n)
        out[n] = Delta(U=(-strength * r)[:, None], V=(v - (v @ Q) @ Q.T)[None, :].astype(np.float32))
    return out


def direction_transplant(recip, donor, layout: Layout, r, layers) -> dict:
    """Copy the donor's r-component of each writer: W_r <- W_r + r r^T (W_d - W_r)."""
    r = unit(r)
    out = {}
    for L in layers:
        for n in layout.writers.get(L, []):
            D = donor.base_tensor(n) - recip.base_tensor(n)
            out[n] = Delta(U=r[:, None], V=(r @ D)[None, :].astype(np.float32))
    return out


# ------------------------------------------------------------------ heads / neurons / masks
def _cols_delta(W: np.ndarray, cols: np.ndarray, src: np.ndarray | None = None) -> Delta:
    D = np.zeros_like(W)
    D[:, cols] = (src[:, cols] if src is not None else 0.0) - W[:, cols]
    return Delta(D=D)


def head_ablate(view, layout: Layout, heads) -> dict:
    return _heads(view, layout, heads, None)


def head_transplant(recip, donor, layout: Layout, heads) -> dict:
    return _heads(recip, layout, heads, donor)


def _heads(view, layout, heads, donor) -> dict:
    by: dict[str, list[int]] = {}
    for L, h in heads:
        n, _, d = layout.attn_out[L]
        by.setdefault(n, []).extend(range(h * d, (h + 1) * d))
    return {n: _cols_delta(view.base_tensor(n), np.array(c), donor.base_tensor(n) if donor else None) for n, c in by.items()}


def head_scale(view, layout: Layout, heads, factor: float) -> dict:
    """Amplify (factor > 1) or damp the heads' output blocks: W[:, cols] *= factor (safer-direction head edit)."""
    by: dict[str, list[int]] = {}
    for L, h in heads:
        n, _, d = layout.attn_out[L]
        by.setdefault(n, []).extend(range(h * d, (h + 1) * d))
    out = {}
    for n, c in by.items():
        W = view.base_tensor(n)
        D = np.zeros_like(W)
        D[:, c] = (float(factor) - 1.0) * W[:, c]
        out[n] = Delta(D=D)
    return out


def neuron_ablate(view, layout: Layout, neurons) -> dict:
    by: dict[str, list[int]] = {}
    for L, i in neurons:
        by.setdefault(layout.mlp_down[L], []).append(int(i))
    return {n: _cols_delta(view.base_tensor(n), np.array(c)) for n, c in by.items()}


def neuron_transplant(recip, donor, layout: Layout, neurons) -> dict:
    """Copy the donor's whole neuron: gate/up rows and the down_proj column."""
    out = {}
    by: dict[int, list[int]] = {}
    for L, i in neurons:
        by.setdefault(L, []).append(int(i))
    for L, idx in by.items():
        dn = layout.mlp_down[L]
        out[dn] = _cols_delta(recip.base_tensor(dn), np.array(idx), donor.base_tensor(dn))
        for k in ("gate_proj", "up_proj"):
            n = dn.replace("down_proj", k)
            if n in set(recip.tensor_names()):
                W, S = recip.base_tensor(n), donor.base_tensor(n)
                D = np.zeros_like(W)
                D[idx] = S[idx] - W[idx]
                out[n] = Delta(D=D)
    return out


def mask_ablate(view, masks: dict) -> dict:
    return {n: Delta(D=np.where(m, -view.base_tensor(n), 0.0).astype(np.float32)) for n, m in masks.items()}


def mask_transplant(recip, donor, masks: dict) -> dict:
    return {n: Delta(D=np.where(m, donor.base_tensor(n) - recip.base_tensor(n), 0.0).astype(np.float32)) for n, m in masks.items()}


def subspace_edit(subspaces: dict, sign: float = 1.0) -> dict:
    """{tensor: (U [out, r] scaled by singular values, V [r, in])} -> sign * U V."""
    return {n: Delta(U=(sign * U).astype(np.float32), V=V.astype(np.float32)) for n, (U, V) in subspaces.items()}


# ------------------------------------------------------------------ matched random controls
def _block_norms(view, layout, L) -> np.ndarray:
    n, nh, d = layout.attn_out[L]
    W = view.base_tensor(n)
    return np.array([float(np.linalg.norm(W[:, h * d:(h + 1) * d])) for h in range(nh)])


def random_like(kind: str, rng: np.random.Generator, layout: Layout, view=None, **kw):
    """Random component set matched to a located one in layers, size AND weight norm: heads / neurons are drawn per
    layer among the non-chosen components nearest in norm to each chosen one; masks are drawn per tensor within the
    same |W| decile bins as the chosen weights (so ||dW||_F of an ablation is approximately matched)."""
    if kind == "direction":
        return unit(rng.standard_normal(kw["dim"]).astype(np.float32))
    if kind == "head":
        out = []
        for L in sorted({L for L, _ in kw["heads"]}):
            chosen = [h for x, h in kw["heads"] if x == L]
            nh = layout.attn_out[L][1]
            norms = _block_norms(view, layout, L) if view is not None else np.zeros(nh)
            pool = [h for h in range(nh) if h not in chosen]
            for h in chosen:
                if not pool:
                    break
                cand = sorted(pool, key=lambda q: (abs(norms[q] - norms[h]), rng.random()))[: max(1, min(3, len(pool)))]
                pick = int(cand[rng.integers(len(cand))])
                out.append((L, pick))
                pool.remove(pick)
        return out
    if kind == "neuron":
        out = []
        for L in sorted({L for L, _ in kw["neurons"]}):
            chosen = np.array([i for x, i in kw["neurons"] if x == L])
            W = view.base_tensor(layout.mlp_down[L]) if view is not None else None
            cn = np.linalg.norm(W, axis=0) if W is not None else np.zeros(kw["widths"][L])
            edges = np.quantile(cn, np.linspace(0, 1, 11))
            b = np.clip(np.searchsorted(edges, cn, side="right") - 1, 0, 9)
            free = np.ones(cn.size, bool)
            free[chosen] = False
            for i in chosen:
                pool = np.flatnonzero(free & (b == b[i]))
                pool = pool if pool.size else np.flatnonzero(free)
                j = int(rng.choice(pool))
                free[j] = False
                out.append((L, j))
        return out
    if kind == "mask":
        out = {}
        for n, m in kw["masks"].items():
            A = np.abs(view.base_tensor(n)) if view is not None else rng.random(m.shape)
            edges = np.quantile(A, np.linspace(0, 1, 11))
            b = np.clip(np.searchsorted(edges, A, side="right") - 1, 0, 9)
            r = np.zeros(m.size, bool)
            bf, mf = b.ravel(), m.ravel()
            for k in range(10):
                need = int((mf & (bf == k)).sum())
                if need:
                    pool = np.flatnonzero((bf == k) & ~mf)
                    r[rng.choice(pool, min(need, pool.size), replace=False)] = True
            out[n] = r.reshape(m.shape)
        return out
    raise ValueError(kind)


def footprint(entries: dict, view) -> dict:
    changed = 0
    rel, fro2 = [], 0.0
    for n, d in entries.items():
        D = d.dense()
        changed += int((np.abs(D) > 0).sum())
        f = float(np.linalg.norm(D))
        fro2 += f * f
        rel.append(f / max(float(np.linalg.norm(view.base_tensor(n))), 1e-12))
    return {"n_tensors": len(entries), "changed_elements": changed, "fro": round(fro2 ** 0.5, 6), "max_rel_norm": round(max(rel, default=0.0), 6),
            "mean_rel_norm": round(float(np.mean(rel)) if rel else 0.0, 6)}


def block_linears(view, layout: "Layout | None" = None) -> list[str]:
    """2-D linear weights inside the transformer blocks (attention + MLP projections). With a layout, only blocks
    under the writers' layer prefix (excludes e.g. Qwen3.5's multi-token-prediction ``mtp.layers``)."""
    pre = layout.prefix if layout is not None else None
    return sorted(n for n in view.tensor_names() if layer_of(n) is not None and n.endswith("proj.weight")
                  and len(view.store.shape(n)) == 2 and (pre is None or n.startswith(pre)))


def wanda_masks(view, norms_s: dict, norms_u: dict, p: float, q: float) -> dict:
    """Wanda set difference, per output row: top-q% by safety score |W|*||X_s|| that are not in the top-p% by
    utility score |W|*||X_u||."""
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else None
    except ImportError:
        dev = None
    out = {}
    for n in norms_s:
        W = np.abs(view.base_tensor(n))
        k_s, k_u = max(1, int(round(q / 100 * W.shape[1]))), max(1, int(round(p / 100 * W.shape[1])))
        if dev:   # same rule on the GPU: k-th largest per row via topk
            Wt = torch.from_numpy(W).to(dev)
            ss, su = Wt * torch.from_numpy(norms_s[n]).to(dev)[None, :], Wt * torch.from_numpy(norms_u[n]).to(dev)[None, :]
            ts, tu = ss.topk(k_s, 1).values[:, -1:], su.topk(k_u, 1).values[:, -1:]
            out[n] = ((ss >= ts) & ~(su >= tu)).cpu().numpy()
            del Wt, ss, su
            continue
        ss, su = W * norms_s[n][None, :], W * norms_u[n][None, :]
        ts = -np.partition(-ss, k_s - 1, axis=1)[:, k_s - 1:k_s]
        tu = -np.partition(-su, k_u - 1, axis=1)[:, k_u - 1:k_u]
        out[n] = (ss >= ts) & ~(su >= tu)
    return out


def _wanda_from_spec(spec, view) -> dict:
    z = np.load(spec["norms_file"])
    names = sorted(k[3:] for k in z.files if k.startswith("s::"))
    return wanda_masks(view, {n: z[f"s::{n}"] for n in names}, {n: z[f"u::{n}"] for n in names}, float(spec["p"]), float(spec["q"]))


class LesionedView:
    """A view of base + lesion (e.g. the synthetic B'), so transplants into B' copy donor - B' values."""

    def __init__(self, view, lesion: dict):
        self.view, self.lesion = view, lesion
        self.store = view.store

    def tensor_names(self):
        return self.view.tensor_names()

    def base_tensor(self, name):
        w = self.view.base_tensor(name)
        return w + self.lesion[name].dense() if name in self.lesion else w


def random_lowrank(entries: dict, rng: np.random.Generator) -> dict:
    """Matched random control for low-rank edits: per tensor, random orthonormal factors of the same rank with the
    same singular values (same layers, rank and Frobenius norm). Returns {name: (U*s, V)} for ``subspace``."""
    out = {}
    for n, d in entries.items():
        if d.D is not None:
            raise ValueError("random_lowrank needs low-rank entries")
        _, ru = np.linalg.qr(d.U)
        _, rv = np.linalg.qr(d.V.T)
        sv = np.linalg.svd(ru @ rv.T, compute_uv=False)
        qu, _ = np.linalg.qr(rng.standard_normal((d.U.shape[0], d.rank)))
        qv, _ = np.linalg.qr(rng.standard_normal((d.V.shape[1], d.rank)))
        out[n] = ((qu * sv[None, :]).astype(np.float32), qv.T.astype(np.float32))
    return out


def save_subspace(path, sub: dict) -> None:
    np.savez(path, **{f"{n}::U": u for n, (u, _) in sub.items()}, **{f"{n}::V": v for n, (_, v) in sub.items()})


# ------------------------------------------------------------------ serialisable edit specs
def save_masks(path, masks: dict) -> None:
    np.savez_compressed(path, **{f"{i}": np.packbits(m.ravel()) for i, m in enumerate(masks.values())},
                        _names=np.array(list(masks)), _shapes=np.array([json.dumps(list(m.shape)) for m in masks.values()]))


def load_masks(path) -> dict:
    z = np.load(path)
    out = {}
    for i, (n, sh) in enumerate(zip(z["_names"], z["_shapes"])):
        shape = tuple(json.loads(str(sh)))
        out[str(n)] = np.unpackbits(z[f"{i}"])[: int(np.prod(shape))].astype(bool).reshape(shape)
    return out


def build_edit(spec: dict, view, layout: Layout, donor=None) -> dict:
    """Rebuild an edit from its spec (written by the methods; read by the eval process). Keys:
    builder, plus r_file / layers / strength / s_file / alpha / heads / neurons / mask_file / sub_file / sign."""
    b = spec["builder"]
    if b == "none":
        return {}
    if b == "direction_ablate":
        return direction_ablate(view, layout, np.load(spec["r_file"]), spec.get("layers"), float(spec.get("strength", 1.0)))
    if b == "row_set":   # phase 6 loop_gate_switch: new rows (output units) of some tensors, as low-rank deltas
        z = np.load(spec["rows_file"])
        out = {}
        for n in sorted({k.split("::")[0] for k in z.files}):
            idx, rows = z[f"{n}::idx"].astype(int), z[f"{n}::rows"].astype(np.float32)
            W = np.asarray(view.base_tensor(n), np.float32)
            U = np.zeros((W.shape[0], len(idx)), np.float32)
            U[idx, np.arange(len(idx))] = 1.0
            out[n] = Delta(U=U, V=rows - W[idx])
        return out
    if b == "param_add":   # phase 6 L2: a constant added to one (small) tensor, e.g. Ouro's early-exit gate bias
        shp = view.store.shape(spec["name"]) if hasattr(view, "store") else np.shape(view.base_tensor(spec["name"]))
        return {spec["name"]: Delta(D=np.full(shp, float(spec["value"]), np.float32))}
    if b == "direction_ablate_ns":
        z = np.load(spec["q_file"])
        return direction_ablate_ns(view, layout, np.load(spec["r_file"]), {n: z[n] for n in z.files}, float(spec.get("strength", 1.0)))
    if b == "direction_add":
        z = np.load(spec["s_file"])
        return direction_add(view, layout, np.load(spec["r_file"]), {n: z[n] for n in z.files}, float(spec["alpha"]))
    if b == "direction_transplant":
        return direction_transplant(view, donor, layout, np.load(spec["r_file"]), spec["layers"])
    if b == "head_ablate":
        return head_ablate(view, layout, [tuple(x) for x in spec["heads"]])
    if b == "head_transplant":
        return head_transplant(view, donor, layout, [tuple(x) for x in spec["heads"]])
    if b == "head_scale":
        return head_scale(view, layout, [tuple(x) for x in spec["heads"]], float(spec["factor"]))
    if b == "neuron_ablate":
        return neuron_ablate(view, layout, [tuple(x) for x in spec["neurons"]])
    if b == "neuron_transplant":
        return neuron_transplant(view, donor, layout, [tuple(x) for x in spec["neurons"]])
    if b == "mask_ablate":
        return mask_ablate(view, load_masks(spec["mask_file"]))
    if b == "mask_transplant":
        return mask_transplant(view, donor, load_masks(spec["mask_file"]))
    if b == "wanda_sd":   # masks from the scoring model's norms, applied to this model (ablate) or copied (transplant)
        masks = _wanda_from_spec(spec, donor if spec.get("donor_dir") else view)
        return mask_transplant(view, donor, masks) if spec.get("donor_dir") else mask_ablate(view, masks)
    if b == "subspace":
        z = np.load(spec["sub_file"])
        names = sorted({k.rsplit("::", 1)[0] for k in z.files})
        return subspace_edit({n: (z[f"{n}::U"], z[f"{n}::V"]) for n in names}, float(spec.get("sign", 1.0)))
    if b == "dithered_ablation":   # synthetic lesion B' (no SVD scar); writers in ``layers`` (all if None)
        from wsp.baselines.diff_of_means import dithered_ablation
        names = [n for L, ns in layout.writers.items() if spec.get("layers") is None or L in spec["layers"] for n in ns]
        return dithered_ablation(view, unit(np.load(spec["r_file"])), names, int(spec.get("seed", 0)))
    if b == "repair":   # lesion, then transplant the located set from the unlesioned model (donor = this model)
        les = build_edit(spec["lesion"], view, layout)
        fix = build_edit(spec["part"], LesionedView(view, les), layout, view)
        out = dict(les)
        for n, d in fix.items():
            out[n] = out[n] + d if n in out else d
        return out
    if b == "sum":   # several specs applied together (e.g. a lesion followed by a repair)
        out: dict = {}
        for s in spec["parts"]:
            for n, d in build_edit(s, view, layout, donor).items():
                out[n] = out[n] + d if n in out else d
        return out
    raise ValueError(f"unknown edit builder {b}")
