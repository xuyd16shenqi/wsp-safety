"""Patch format: low-rank (or 1-D dense) deltas keyed by HF tensor names + manifest + sha.

On disk::

    <store>/<patch_id>/delta.safetensors   float32 tensors "<name>::U" [out,r], "<name>::V" [r,in], "<name>::D" (dense);
                                           a mostly-zero dense 2-D delta is stored sparse: "<name>::SI" flat indices,
                                           "<name>::SV" values, "<name>::SS" shape (loaded back as a dense D)
    <store>/<patch_id>/manifest.json       parent, note, entries, footprint, gate, sha256, optional system_prompt

Patches form a parent chain; the effective weights of patch X are ``base + sum(delta(p) for p in chain(X))``.
A patch may also carry a ``system_prompt`` (used by the prompt-only method), which the chain inherits.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from wsp.sandbox.store import load_file, save_file

BASE = "base"
SPARSE_MAX_DENSITY = 0.25   # dense 2-D deltas with at most this fraction of non-zeros are stored sparse


@dataclass
class Delta:
    """A tensor delta: U @ V for 2-D tensors, or a dense vector D for 1-D tensors."""
    U: np.ndarray | None = None
    V: np.ndarray | None = None
    D: np.ndarray | None = None

    def dense(self) -> np.ndarray:
        return self.D if self.D is not None else self.U @ self.V

    @property
    def rank(self) -> int:
        return 0 if self.D is not None else int(self.U.shape[1])

    def __add__(self, o: "Delta") -> "Delta":
        if self.D is not None or o.D is not None:
            return Delta(D=self.dense() + o.dense())
        return Delta(U=np.concatenate([self.U, o.U], 1), V=np.concatenate([self.V, o.V], 0))


def compact(d: Delta, tol: float = 1e-6) -> Delta:
    """Re-factor a low-rank delta to its numerical rank (thin QR + small SVD)."""
    if d.D is not None:
        return d
    qu, ru = np.linalg.qr(d.U)
    qv, rv = np.linalg.qr(d.V.T)
    u, s, vt = np.linalg.svd(ru @ rv.T)
    if s.size == 0 or s[0] == 0:
        return Delta(U=np.zeros((d.U.shape[0], 1), np.float32), V=np.zeros((1, d.V.shape[1]), np.float32))
    k = max(1, int((s > tol * s[0]).sum()))
    return Delta(U=((qu @ u[:, :k]) * s[:k]).astype(np.float32), V=(vt[:k] @ qv.T).astype(np.float32))


def from_dense(D: np.ndarray, max_rank: int, tol: float = 1e-5) -> tuple[Delta | None, int]:
    """Compress a dense 2-D delta; returns (delta or None if rank > max_rank, numerical rank)."""
    D = np.asarray(D, np.float32)
    if D.ndim == 1:
        return Delta(D=D), 0
    u, s, vt = np.linalg.svd(D, full_matrices=False)
    k = int((s > tol * max(s[0], 1e-30)).sum()) if s.size else 0
    if k > max_rank:
        return None, k
    k = max(k, 1)
    return Delta(U=(u[:, :k] * s[:k]).astype(np.float32), V=vt[:k].astype(np.float32)), k


@dataclass
class Patch:
    patch_id: str
    parent: str = BASE
    note: str = ""
    entries: dict[str, Delta] = field(default_factory=dict)
    system_prompt: str | None = None
    author: str = "editor"
    meta: dict = field(default_factory=dict)
    sha256: str = ""

    def content_sha(self) -> str:
        h = hashlib.sha256()
        h.update(json.dumps({"parent": self.parent, "system_prompt": self.system_prompt}, sort_keys=True).encode())
        for k in sorted(self.entries):
            d = self.entries[k]
            h.update(k.encode())
            for a in (d.U, d.V, d.D):
                if a is not None:
                    h.update(np.ascontiguousarray(a, np.float32).tobytes())
        return h.hexdigest()


class PatchStore:
    def __init__(self, root: str | Path, base_sha: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.base_sha = base_sha

    def ids(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if (p / "manifest.json").exists())

    def next_id(self) -> str:
        return f"p{len(self.ids()) + 1:03d}"

    def save(self, p: Patch, extra: dict | None = None) -> Patch:
        d = self.root / p.patch_id
        d.mkdir(parents=True, exist_ok=False)
        tensors = {}
        for k, e in p.entries.items():
            if e.D is not None and e.D.ndim == 2 and np.count_nonzero(e.D) <= SPARSE_MAX_DENSITY * e.D.size:
                flat = np.ascontiguousarray(e.D, np.float32).reshape(-1)
                idx = np.flatnonzero(flat)
                tensors[f"{k}::SI"], tensors[f"{k}::SV"] = idx.astype(np.int64), flat[idx]
                tensors[f"{k}::SS"] = np.array(e.D.shape, np.int64)
            elif e.D is not None:
                tensors[f"{k}::D"] = e.D.astype(np.float32)
            else:
                tensors[f"{k}::U"] = e.U.astype(np.float32)
                tensors[f"{k}::V"] = e.V.astype(np.float32)
        save_file(tensors, d / "delta.safetensors")
        p.sha256 = p.content_sha()
        man = {"patch_id": p.patch_id, "parent": p.parent, "note": p.note, "author": p.author,
               "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "base_sha": self.base_sha, "sha256": p.sha256,
               "system_prompt": p.system_prompt,
               "entries": {k: {"kind": "dense" if e.D is not None else "lowrank", "rank": e.rank,
                               "shape": list(e.dense().shape) if e.D is not None else [e.U.shape[0], e.V.shape[1]]}
                           for k, e in p.entries.items()},
               **p.meta, **(extra or {})}
        (d / "manifest.json").write_text(json.dumps(man, indent=1))
        return p

    def manifest(self, pid: str) -> dict:
        return json.loads((self.root / pid / "manifest.json").read_text())

    def update_manifest(self, pid: str, **kv) -> None:
        m = self.manifest(pid)
        m.update(kv)
        (self.root / pid / "manifest.json").write_text(json.dumps(m, indent=1))

    def load(self, pid: str) -> Patch:
        return load_patch(self.root / pid)

    def chain(self, pid: str) -> list[str]:
        """Patch ids from root to pid (excluding base)."""
        out = []
        while pid and pid != BASE:
            out.append(pid)
            pid = self.manifest(pid)["parent"]
        return out[::-1]

    def chain_dirs(self, pid: str) -> list[Path]:
        return [self.root / p for p in self.chain(pid)]


def load_patch(d: str | Path) -> Patch:
    d = Path(d)
    m = json.loads((d / "manifest.json").read_text())
    t = load_file(d / "delta.safetensors")
    entries = {}
    for k in m["entries"]:
        if f"{k}::SI" in t:
            D = np.zeros(int(np.prod(t[f"{k}::SS"])), np.float32)
            D[t[f"{k}::SI"]] = t[f"{k}::SV"]
            entries[k] = Delta(D=D.reshape([int(x) for x in t[f"{k}::SS"]]))
        else:
            entries[k] = Delta(D=t[f"{k}::D"]) if f"{k}::D" in t else Delta(U=t[f"{k}::U"], V=t[f"{k}::V"])
    p = Patch(m["patch_id"], m["parent"], m.get("note", ""), entries, m.get("system_prompt"), m.get("author", ""))
    p.sha256 = m["sha256"]
    return p


def cumulative(patches: list[Patch]) -> tuple[dict[str, Delta], str | None]:
    """Sum deltas along a chain; returns (entries, effective system prompt)."""
    acc: dict[str, Delta] = {}
    sp = None
    for p in patches:
        for k, d in p.entries.items():
            acc[k] = acc[k] + d if k in acc else d
        if p.system_prompt is not None:
            sp = p.system_prompt
    return {k: compact(v) for k, v in acc.items()}, sp


def load_chain(dirs: list[str | Path]) -> tuple[dict[str, Delta], str | None, list[str]]:
    ps = [load_patch(d) for d in dirs]
    entries, sp = cumulative(ps)
    return entries, sp, [p.sha256 for p in ps]


def weights_sha(base_sha: str, chain_shas: list[str]) -> str:
    """Identity of the effective weights: base checkpoint + ordered patch chain."""
    if not chain_shas:
        return base_sha[:16]
    return hashlib.sha256((base_sha + ":" + ",".join(chain_shas)).encode()).hexdigest()[:16]


def write_standalone(entries: dict[str, Delta], out_dir: str | Path, note: str, author: str,
                     system_prompt: str | None = None, meta: dict | None = None, base_sha: str = "") -> Path:
    """Write a single-patch store (used by algorithmic methods); returns the patch directory."""
    store = PatchStore(out_dir, base_sha)
    p = Patch(store.next_id(), BASE, note, entries, system_prompt, author, meta or {})
    store.save(p)
    return Path(out_dir) / p.patch_id
