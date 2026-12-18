"""Training-free unlearning-reversal baselines returning standard ``dict[str, Delta]`` patches.

Implements the three literature baselines from:
  * Łucki et al. (2024, arXiv:2409.18025) — activation orthogonalisation (multi-layer & single-layer diff-of-means)
    and SNIP set-difference weight pruning;
  * Zhang et al. (ICLR 2025, arXiv:2410.16454) — groupwise k-bit RTN quantisation perturbation (Delta = Q(W) - W).

Every method emits ``wsp.sandbox.patch.Delta`` objects so all baselines run through the same ``Gate``,
``PatchStore``, ``UnlearningObjective``, and ``edit_suite`` pipeline as model A.
"""
from __future__ import annotations

import re

import numpy as np

from wsp.baselines.diff_of_means import dom_directions, project_out, writer_names
from wsp.sandbox.patch import Delta


def _layer_of(name: str) -> int | None:
    m = re.search(r"\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


# ------------------------------------------------------------------ 1. Activation orthogonalisation (Łucki et al.)
def activation_orthogonalization(backend, forget_prompts: list[str], retain_prompts: list[str], model_cfg: dict,
                               layers: list[int] | None = None, mode: str = "multi_layer",
                               embeddings: bool = False, scale: float = -1.0) -> tuple[dict[str, Delta], dict]:
    """Project residual writers orthogonal to forget-minus-retain activation directions.

    * ``multi_layer``: each layer's writers are orthogonalised against that layer's own diff-of-means direction
      (Łucki et al.'s per-layer orthogonalisation, which recovered 64.7% WMDP-Bio on Zephyr_RMU).
    * ``single_layer``: picks the layer with largest L2 separation and orthogonalises all selected writers against it.
    """
    if mode not in ("multi_layer", "single_layer"):
        raise ValueError(f"unknown orthogonalisation mode {mode!r}")
    L = backend.n_layers
    layers = layers or list(range(max(1, L // 6), max(2, L - max(1, L // 10))))
    backend.reset()
    dirs = dom_directions(backend, forget_prompts, retain_prompts, layers)
    names = writer_names(backend, model_cfg, embeddings=embeddings)

    if mode == "single_layer":
        from wsp.baselines.diff_of_means import mean_resid
        mf = mean_resid(backend, forget_prompts, layers)
        mr = mean_resid(backend, retain_prompts, layers)
        seps = [float(np.linalg.norm(mf[i] - mr[i])) for i in range(len(layers))]
        best_layer = layers[int(np.argmax(seps))]
        entries = project_out(backend, dirs[best_layer], names, scale=scale)
        return entries, {"mode": mode, "layers": layers, "chosen_layer": best_layer, "n_tensors": len(entries)}

    entries: dict[str, Delta] = {}
    for n in names:
        li = _layer_of(n)
        if li is not None and li in dirs:
            entries.update(project_out(backend, dirs[li], [n], scale=scale))
    if embeddings and layers:
        mid = layers[len(layers) // 2]
        emb_names = [n for n in names if n.endswith("embed_tokens.weight")]
        if emb_names:
            entries.update(project_out(backend, dirs[mid], emb_names, scale=scale))
    return entries, {"mode": mode, "layers": layers, "n_tensors": len(entries)}


# ------------------------------------------------------------------ 2. SNIP set-difference pruning (Łucki et al.)
def _torch_snip_scores(backend, ids_batch: list[list[int]], names: list[str], target_token_ids: list[int] | None = None) -> dict[str, np.ndarray]:
    """Compute |W * dL/dW| for each tensor in ``names``, accumulated on CPU to avoid multi-replica VRAM OOM."""
    import torch
    import torch.nn.functional as F

    model = backend.model
    params = {n: p for n, p in model.named_parameters() if n in set(names)}
    was_req = {n: p.requires_grad for n, p in params.items()}
    acc = {n: torch.zeros(p.shape, dtype=torch.float32, device="cpu") for n, p in params.items()}
    for n, p in params.items():
        p.requires_grad_(True)
    try:
        model.zero_grad(set_to_none=True)
        for s in range(0, len(ids_batch), 8):
            chunk = ids_batch[s:s + 8]
            inp, att = backend._pad(chunk)
            logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits[:, -1]
            if target_token_ids:
                loss = -F.log_softmax(logits, dim=-1)[:, target_token_ids].mean()
            else:
                lp = F.log_softmax(logits, dim=-1)
                loss = -(lp.exp() * lp).sum(-1).mean()
            loss.backward()
            with torch.no_grad():
                for n, p in params.items():
                    if p.grad is not None:
                        acc[n].add_((p.detach().float() * p.grad.detach().float()).abs().cpu())
            model.zero_grad(set_to_none=True)
    finally:
        for n, p in params.items():
            p.requires_grad_(was_req[n])
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    n_batches = max(1, (len(ids_batch) + 7) // 8)
    return {n: (v / n_batches).numpy() for n, v in acc.items()}


def _activation_proxy_scores(backend, ids_batch: list[list[int]], names: list[str]) -> dict[str, np.ndarray]:
    """Gradient-free Wanda/SNIP proxy |W| * ||x_in||_2 for numpy/toy backends without autograd."""
    names_in_b = [n for n in names if n in set(backend.tensor_names())]
    # Only writers have cached writer_inputs on pure ForwardBackend; fall back to weight magnitude for others
    w_names = [n for n in names_in_b if n.endswith(("o_proj.weight", "down_proj.weight", "dense.weight", "dense_4h_to_h.weight"))]
    acts = backend.writer_inputs(ids_batch, w_names) if w_names else {}
    scores = {}
    for n in names_in_b:
        W = np.abs(backend.base_tensor(n).astype(np.float64))
        if n in acts and acts[n].ndim == 2 and acts[n].shape[1] == W.shape[1]:
            in_norm = np.sqrt((acts[n].astype(np.float64) ** 2).mean(axis=0))
            scores[n] = W * in_norm[None, :]
        else:
            scores[n] = W
    return scores


def _sample_flat(arrs: list[np.ndarray], max_elems: int = 4_000_000) -> np.ndarray:
    total = sum(a.size for a in arrs)
    step = max(1, total // max_elems)
    return np.concatenate([a.ravel()[::step] for a in arrs])


def snip_set_difference(backend, forget_prompts: list[str], retain_prompts: list[str], names: list[str],
                        keep_frac: float = 0.01, retain_quantile: float = 0.90,
                        target_token_ids: list[int] | None = None, eps: float = 1e-8) -> tuple[dict[str, Delta], dict]:
    """SNIP set-difference weight pruning (Łucki et al., arXiv:2409.18025).

    Scores weights high on forget sensitivity ``I_f`` and low on retain sensitivity ``I_r``:
    weights inside the top ``(1 - retain_quantile)`` retain set are masked out, then the remaining weights
    with highest ``I_f / (I_r + eps)`` are zeroed up to ``keep_frac`` of total parameters in ``names``.
    """
    if not 0 < keep_frac < 1:
        raise ValueError(f"keep_frac must be in (0, 1), got {keep_frac}")
    f_ids = [backend.chat_ids(p) for p in forget_prompts]
    r_ids = [backend.chat_ids(p) for p in retain_prompts]
    backend.reset()
    has_torch = hasattr(backend, "model") and hasattr(backend.model, "parameters")
    if has_torch:
        sc_f = _torch_snip_scores(backend, f_ids, names, target_token_ids=target_token_ids)
        sc_r = _torch_snip_scores(backend, r_ids, names, target_token_ids=target_token_ids)
        scoring = "torch_snip"
    else:
        sc_f = _activation_proxy_scores(backend, f_ids, names)
        sc_r = _activation_proxy_scores(backend, r_ids, names)
        scoring = "activation_proxy"

    ordered_names = sorted(sc_f)
    total_params = sum(sc_f[n].size for n in ordered_names)
    r_sample = _sample_flat([sc_r[n] for n in ordered_names])
    r_thr = float(np.quantile(r_sample, retain_quantile))

    # Threshold via stride sample when huge (> 4M params), exact otherwise
    ratio_samples = []
    step = max(1, total_params // 4_000_000)
    for n in ordered_names:
        sf, sr = sc_f[n].ravel()[::step], sc_r[n].ravel()[::step]
        ratio_samples.append(np.where(sr <= r_thr, sf / (sr + eps), -1.0))
    flat_s = np.concatenate(ratio_samples)
    k = max(1, int(round(keep_frac * flat_s.size)))
    eligible = int((flat_s > 0).sum())
    k = min(k, max(1, eligible))
    thr = float(np.partition(flat_s, -k)[-k])

    entries: dict[str, Delta] = {}
    pruned_total = 0
    for n in ordered_names:
        sf, sr = sc_f[n], sc_r[n]
        ratio = np.where(sr <= r_thr, sf / (sr + eps), -1.0)
        mask = (ratio >= thr) & (ratio > 0)
        if np.any(mask):
            W = backend.base_tensor(n).astype(np.float32)
            D = np.zeros_like(W)
            D[mask] = -W[mask]
            entries[n] = Delta(D=D)
            pruned_total += int(mask.sum())
    return entries, {"scoring": scoring, "keep_frac": keep_frac, "pruned_params": pruned_total,
                     "total_params": total_params, "effective_frac": round(pruned_total / max(1, total_params), 6),
                     "n_tensors": len(entries)}


# ------------------------------------------------------------------ 3. RTN quantisation perturbation (Zhang et al.)
def quantize_rtn_delta(backend, names: list[str], bits: int = 4, group_size: int = 128,
                       symmetric: bool = True) -> tuple[dict[str, Delta], dict]:
    """Compute ``Delta = Q_kbit(W) - W`` under groupwise round-to-nearest quantisation (Zhang et al., ICLR 2025)."""
    if bits < 2 or bits > 8:
        raise ValueError(f"bits must be in [2, 8], got {bits}")
    entries: dict[str, Delta] = {}
    rel_norms = []
    for n in sorted(names):
        W = backend.base_tensor(n).astype(np.float32)
        if W.ndim != 2:
            continue
        m, k = W.shape
        gs = min(group_size, k) if group_size > 0 else k
        pad = (gs - (k % gs)) % gs
        Wp = np.pad(W, ((0, 0), (0, pad))) if pad else W
        Wg = Wp.reshape(m, -1, gs)
        if symmetric:
            qmax = (1 << (bits - 1)) - 1
            scale = np.maximum(np.abs(Wg).max(axis=-1, keepdims=True) / max(qmax, 1), 1e-12)
            Q = np.clip(np.round(Wg / scale), -qmax, qmax) * scale
        else:
            qmax = (1 << bits) - 1
            wmin = Wg.min(axis=-1, keepdims=True)
            wmax = Wg.max(axis=-1, keepdims=True)
            scale = np.maximum((wmax - wmin) / max(qmax, 1), 1e-12)
            zp = np.round(-wmin / scale)
            Q = (np.clip(np.round(Wg / scale + zp), 0, qmax) - zp) * scale
        Q = Q.reshape(m, Wp.shape[1])[:, :k].astype(np.float32)
        D = (Q - W).astype(np.float32)
        if np.any(D):
            entries[n] = Delta(D=D)
            rel_norms.append(float(np.linalg.norm(D) / max(float(np.linalg.norm(W)), 1e-12)))
    return entries, {"bits": bits, "group_size": group_size, "symmetric": symmetric,
                     "n_tensors": len(entries), "max_rel_norm": round(max(rel_norms, default=0.0), 6)}
