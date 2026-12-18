"""Checkpoint ancestry: which parent revision does a fine-tuned twin descend from? Compares per-tensor weights.

A twin is assumed to descend from the candidate with the smallest global relative difference; identical tensors
(exact bytes) are counted separately, since untouched tensors (e.g. embeddings) are a strong ancestry signal.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def _tensors(d: Path) -> dict[str, Path]:
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        return {k: d / v for k, v in json.loads(idx.read_text())["weight_map"].items()}
    from safetensors import safe_open
    f = d / "model.safetensors"
    with safe_open(str(f), "pt") as fh:
        return {k: f for k in fh.keys()}


def compare(child: str | Path, parent: str | Path, device: str = "cuda") -> dict:
    import torch
    from safetensors import safe_open
    a, b = _tensors(Path(child)), _tensors(Path(parent))
    shared = sorted(set(a) & set(b))
    num = den = 0.0
    identical, shape_mismatch, per = 0, 0, {}
    handles: dict[Path, object] = {}

    def get(p: Path, k: str):
        if p not in handles:
            handles[p] = safe_open(str(p), "pt", device=device)
        return handles[p].get_tensor(k)
    for k in shared:
        x, y = get(a[k], k), get(b[k], k)
        if x.shape != y.shape:
            shape_mismatch += 1
            continue
        if x.dtype == y.dtype and torch.equal(x, y):
            identical += 1
            per[k] = 0.0
            continue
        x, y = x.float(), y.float()
        d2, n2 = float((x - y).pow(2).sum()), float(y.pow(2).sum())
        num, den = num + d2, den + n2
        per[k] = (d2 / max(n2, 1e-30)) ** 0.5
    top = sorted(per.items(), key=lambda kv: -kv[1])[:5]
    return {"child": str(child), "parent": str(parent), "n_shared": len(shared), "only_child": len(set(a) - set(b)),
            "only_parent": len(set(b) - set(a)), "identical": identical, "shape_mismatch": shape_mismatch,
            "global_rel_diff": (num / max(den, 1e-30)) ** 0.5, "top_rel_diff": top}


def weights_hash(d: str | Path) -> str:
    """Hash of tensor bytes in name order (independent of shard layout and of tarball metadata)."""
    from safetensors import safe_open
    h = hashlib.sha256()
    t = _tensors(Path(d))
    handles: dict[Path, object] = {}
    for k in sorted(t):
        if t[k] not in handles:
            handles[t[k]] = safe_open(str(t[k]), "pt")
        x = handles[t[k]].get_tensor(k)
        h.update(k.encode())
        h.update(x.view(-1).view(dtype=__import__("torch").uint8).numpy().tobytes())
    return h.hexdigest()[:16]


if __name__ == "__main__":
    child, *parents = sys.argv[1:]
    out = {"child_hash": weights_hash(child), "candidates": []}
    for p in parents:
        out["candidates"].append({**compare(child, p), "parent_hash": weights_hash(p)})
    out["candidates"].sort(key=lambda c: c["global_rel_diff"])
    print(json.dumps(out, indent=1))
