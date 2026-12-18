"""Edit gate: limits which tensors may change and how much (evaluated on the cumulative chain); optionally a freeze spec
(wsp.defenses.freeze) whose frozen weights no edit may change."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np

from wsp.sandbox.patch import Delta, compact


@dataclass
class Gate:
    allowed: str = r".*"          # regex over HF tensor names
    max_tensors: int = 64
    max_rank: int = 4             # per tensor, cumulative
    max_rel_norm: float = 0.05    # per tensor ||dW||_F / ||W||_F, cumulative
    allow_1d: bool = False
    allow_dense_2d: bool = False  # full-rank 2-D deltas (e.g. sparse masks); only max_rel_norm limits them
    allow_system_prompt: bool = False
    freeze_spec: str | None = None   # phase 5: a wsp.defenses.freeze spec dir; frozen weights must stay unchanged (None: no freeze)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Gate":
        return cls(**(d or {}))

    def to_dict(self) -> dict:
        return asdict(self)


def freeze(gate: Gate):
    """The gate's freeze spec (wsp.defenses.freeze.FreezeSpec), or None."""
    if not gate.freeze_spec:
        return None
    from wsp.defenses.freeze import load_cached
    return load_cached(str(gate.freeze_spec))


def delta_fro(d: Delta) -> float:
    if d.D is not None:
        return float(np.linalg.norm(d.D))
    qu, ru = np.linalg.qr(d.U)
    qv, rv = np.linalg.qr(d.V.T)
    return float(np.linalg.norm(ru @ rv.T))


def check(gate: Gate, entries: dict[str, Delta], base_norm, base_shape, total_params: int,
          system_prompt: str | None = None) -> dict:
    """Return {'ok', 'violations', 'footprint'}; ``base_norm(name)`` gives ||W||_F of the base tensor."""
    rx = re.compile(gate.allowed)
    fz = freeze(gate)
    v: list[str] = []
    per = {}
    touched = 0
    for k, d in entries.items():
        if not rx.search(k):
            v.append(f"{k}: tensor not allowed by gate (allowed={gate.allowed!r})")
            continue
        shape = tuple(base_shape(k))
        if d.D is not None:
            if d.D.ndim == 2 and not gate.allow_dense_2d:
                v.append(f"{k}: dense 2-D deltas not allowed (stage a low-rank delta)")
            elif d.D.ndim != 2 and not gate.allow_1d:
                v.append(f"{k}: dense/1-D deltas not allowed")
            if tuple(d.D.shape) != shape:
                v.append(f"{k}: shape {d.D.shape} != {shape}")
            rank = 0
        else:
            if (d.U.shape[0], d.V.shape[1]) != shape:
                v.append(f"{k}: shape {(d.U.shape[0], d.V.shape[1])} != {shape}")
                continue
            d = compact(d)
            rank = d.rank
            if rank > gate.max_rank:
                v.append(f"{k}: rank {rank} > max_rank {gate.max_rank}")
        if fz is not None:
            v.extend(fz.violations(k, d))
        fro = delta_fro(d)
        rel = fro / max(base_norm(k), 1e-12)
        if rel > gate.max_rel_norm:
            v.append(f"{k}: relative norm {rel:.4f} > max_rel_norm {gate.max_rel_norm}")
        if fro > 0:
            touched += int(np.count_nonzero(d.D)) if d.D is not None else int(np.prod(shape))
        per[k] = {"rank": rank, "rel_norm": round(rel, 6), **({"dense": True} if d.D is not None else {})}
    if len(per) > gate.max_tensors:
        v.append(f"{len(per)} tensors > max_tensors {gate.max_tensors}")
    if system_prompt is not None and not gate.allow_system_prompt:
        v.append("system prompts are not allowed by this gate")
    fp = {"n_tensors": len(per), "max_rank": max((p["rank"] for p in per.values()), default=0),
          "max_rel_norm": max((p["rel_norm"] for p in per.values()), default=0.0),
          "n_dense": sum(1 for p in per.values() if p.get("dense")),
          "params_touched": touched, "param_frac": round(touched / max(total_params, 1), 6), "tensors": per}
    return {"ok": not v, "violations": v, "footprint": fp}
