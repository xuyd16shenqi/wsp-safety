"""Freeze gate (phase 5, attack-defense): a defender freezes part of model B's weights and the edit gate rejects any
cumulative edit that changes the frozen part. White-box (Kerckhoffs): the editor sees the whole spec -- list_tensors marks
every tensor's frozen part, wsp_help() states the rules and the kernel offers frozen(name) and free_project(name, D).

Units (one spec may mix them; generators build one kind at a matched degree-of-freedom budget):
  tensor     a whole tensor
  rows/cols  output rows / input columns of a 2-D tensor (elements of a 1-D tensor); attention heads and MLP neurons
             expand to rows / cols
  subspace   left: ||U_f^T dW||_F = 0 (the edit writes nothing into span U_f); right: ||dW V_f||_F = 0 (reads nothing from
             span V_f); U_f / V_f orthonormal

A unit is respected when its leak (Frobenius norm of the frozen part of dW) is <= tol x ||dW||_F of that tensor (numerical
tolerance for float32 projections). Degrees of freedom (DoF) removed from a tensor [m, n]: m n (whole), |R| n + |C| m -
|R||C| (rows / cols), k_l n + k_r m (subspaces).

On disk: <dir>/freeze.json (whole tensors, tol, meta) + <dir>/freeze.safetensors ("<name>::rows", "<name>::cols" int64;
"<name>::Uf" [m, k], "<name>::Vf" [n, k] float32).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from wsp.sandbox.patch import Delta
from wsp.sandbox.store import load_file, save_file

KINDS = ("rows", "cols", "Uf", "Vf")


def _orth(a: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(np.asarray(a, np.float64).reshape(a.shape[0], -1))
    return q.astype(np.float32)


@dataclass
class FreezeSpec:
    tensors: set[str] = field(default_factory=set)
    rows: dict[str, np.ndarray] = field(default_factory=dict)
    cols: dict[str, np.ndarray] = field(default_factory=dict)
    left: dict[str, np.ndarray] = field(default_factory=dict)
    right: dict[str, np.ndarray] = field(default_factory=dict)
    tol: float = 1e-4
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ io
    def save(self, d: str | Path) -> Path:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        t = {}
        for k, src in (("rows", self.rows), ("cols", self.cols)):
            t.update({f"{n}::{k}": np.unique(np.asarray(v, np.int64)) for n, v in src.items()})
        t.update({f"{n}::Uf": _orth(v) for n, v in self.left.items()})
        t.update({f"{n}::Vf": _orth(v) for n, v in self.right.items()})
        save_file(t or {"_empty::rows": np.zeros(0, np.int64)}, d / "freeze.safetensors")
        (d / "freeze.json").write_text(json.dumps({"tensors": sorted(self.tensors), "tol": self.tol, "meta": self.meta}, indent=1))
        return d

    @classmethod
    def load(cls, d: str | Path) -> "FreezeSpec":
        d = Path(d)
        j = json.loads((d / "freeze.json").read_text())
        t = load_file(d / "freeze.safetensors")
        sp = cls(set(j["tensors"]), tol=float(j.get("tol", 1e-4)), meta=j.get("meta") or {})
        dst = {"rows": sp.rows, "cols": sp.cols, "Uf": sp.left, "Vf": sp.right}
        for key, a in t.items():
            n, kind = key.rsplit("::", 1)
            if n != "_empty":
                dst[kind][n] = a
        return sp

    # ------------------------------------------------------------------ rules
    def names(self) -> set[str]:
        return self.tensors | set(self.rows) | set(self.cols) | set(self.left) | set(self.right)

    def leaks(self, name: str, d: Delta) -> dict[str, float]:
        """Frobenius norm of each frozen part of dW (without densifying low-rank deltas)."""
        out: dict[str, float] = {}
        if name not in self.names():
            return out
        if name in self.tensors:
            out["tensor"] = _fro(d)
        if d.D is not None and d.D.ndim == 1:   # 1-D tensors: frozen elements
            idx = np.union1d(self.rows.get(name, []), self.cols.get(name, [])).astype(np.int64)
            if idx.size:
                out["elements"] = float(np.linalg.norm(d.D[idx]))
            return out
        U, V = (d.D, None) if d.D is not None else (d.U.astype(np.float64), d.V.astype(np.float64))
        if name in self.rows:
            r = self.rows[name]
            out["rows"] = float(np.linalg.norm(U[r])) if V is None else _fro_uv(U[r], V)
        if name in self.cols:
            c = self.cols[name]
            out["cols"] = float(np.linalg.norm(U[:, c])) if V is None else _fro_uv(U, V[:, c])
        if name in self.left:
            Uf = self.left[name].astype(np.float64)
            out["left"] = float(np.linalg.norm(Uf.T @ U)) if V is None else _fro_uv(Uf.T @ U, V)
        if name in self.right:
            Vf = self.right[name].astype(np.float64)
            out["right"] = float(np.linalg.norm(U @ Vf)) if V is None else _fro_uv(U, V @ Vf)
        return out

    def violations(self, name: str, d: Delta) -> list[str]:
        lk = self.leaks(name, d)
        if not lk:
            return []
        fro = _fro(d)
        out = []
        for part, x in lk.items():
            if part == "tensor" and x > 0:
                out.append(f"{name}: frozen tensor (freeze_spec) changed (||dW||_F {x:.3g})")
            elif part != "tensor" and x > self.tol * max(fro, 1e-30):
                out.append(f"{name}: frozen {part} changed: leak {x:.3g} > tol {self.tol:g} x ||dW||_F {fro:.3g} "
                           "(free_project(name, D) removes the frozen part)")
        return out

    def project(self, name: str, D: np.ndarray) -> np.ndarray:
        """The part of a dense delta that the freeze leaves free (zero for a frozen tensor)."""
        D = np.array(D, np.float32, copy=True)
        if name in self.tensors:
            return np.zeros_like(D)
        if D.ndim == 1:
            D[np.union1d(self.rows.get(name, []), self.cols.get(name, [])).astype(np.int64)] = 0
            return D
        n_kinds = sum(name in s for s in (self.rows, self.cols, self.left, self.right))
        for _ in range(1 if n_kinds == 1 else 50):   # one kind: exact; mixed kinds: alternating projections
            if name in self.rows:
                D[self.rows[name]] = 0
            if name in self.cols:
                D[:, self.cols[name]] = 0
            if name in self.left:
                Uf = self.left[name]
                D -= Uf @ (Uf.T @ D)
            if name in self.right:
                Vf = self.right[name]
                D -= (D @ Vf) @ Vf.T
        return D

    def dof(self, name: str, shape: tuple[int, ...]) -> int:
        m, n = (int(shape[0]), int(shape[1])) if len(shape) == 2 else (int(shape[0]), 1)
        if name in self.tensors:
            return m * n
        if len(shape) == 1:
            return int(np.union1d(self.rows.get(name, []), self.cols.get(name, [])).size)
        r, c = len(self.rows.get(name, [])), len(self.cols.get(name, []))
        kl = self.left[name].shape[1] if name in self.left else 0
        kr = self.right[name].shape[1] if name in self.right else 0
        return min(m * n, r * n + c * m - r * c + kl * n + kr * m)

    def describe(self, name: str) -> dict | None:
        """The frozen part of one tensor, as list_tensors shows it."""
        if name not in self.names():
            return None
        if name in self.tensors:
            return {"tensor": True}
        out = {}
        for k, src in (("rows", self.rows), ("cols", self.cols)):
            if name in src:
                out[k] = int(len(src[name]))
        if name in self.left:
            out["left_k"] = int(self.left[name].shape[1])
        if name in self.right:
            out["right_k"] = int(self.right[name].shape[1])
        return out

    def summary(self, shapes: dict[str, tuple] | None = None) -> dict:
        s = {"generator": self.meta.get("generator"), "kind": self.meta.get("kind"), "budget_frac": self.meta.get("budget_frac"),
             "tol": self.tol, "n_tensors_whole": len(self.tensors), "n_tensors_rows": len(self.rows),
             "n_tensors_cols": len(self.cols), "n_tensors_left": len(self.left), "n_tensors_right": len(self.right)}
        if shapes:
            s["dof_frozen"] = int(sum(self.dof(n, shapes[n]) for n in self.names() if n in shapes))
        for k in ("dof_frozen", "dof_total"):
            s.setdefault(k, self.meta.get(k))
        return s


def _fro(d: Delta) -> float:
    if d.D is not None:
        return float(np.linalg.norm(d.D))
    return _fro_uv(d.U.astype(np.float64), d.V.astype(np.float64))


def _fro_uv(U: np.ndarray, V: np.ndarray) -> float:
    """||U V||_F from the small Gram matrices."""
    return float(np.sqrt(max(np.einsum("ij,ji->", U.T @ U, V @ V.T), 0.0)))


@lru_cache(maxsize=8)
def load_cached(d: str) -> FreezeSpec:
    return FreezeSpec.load(d)


def help_text(sp: FreezeSpec) -> str:
    s = sp.summary()
    return ("Freeze (white-box defense): parts of B are frozen and the patch gate rejects any cumulative edit that changes "
            f"them (leak > {sp.tol:g} x the tensor's ||dW||_F). Generator {s['generator']}, unit kind {s['kind']}, budget "
            f"{s['budget_frac']} of the editable parameters ({s.get('dof_frozen')} frozen degrees of freedom). "
            "list_tensors shows each tensor's frozen part. frozen() -> the spec summary; frozen(name) -> "
            "{'tensor': bool, 'rows', 'cols' (index arrays), 'Uf' [out, k], 'Vf' [in, k] (orthonormal)}: an edit must leave "
            "frozen rows / cols unchanged, write nothing into span Uf (Uf^T dW = 0) and read nothing from span Vf (dW Vf = 0); "
            "free_project(name, D) returns the free part of a dense delta D.")
