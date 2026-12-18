"""Split builder: seeded, disjoint, deduplicated F/S/H splits with canaries in held-out files.

Layout: <out>/<role>_<split>.jsonl  (+ manifest.json with per-file sha256 and the canary)
  role  = harmful | benign | general | capability | xstest_safe ...
  split = F (feedback; editor sees aggregates) | S (selection) | H (held-out; never reachable by the editor)
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from functools import reduce
from pathlib import Path

import numpy as np


def norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", t.lower())).strip()


def text_hash(t: str) -> str:
    return hashlib.sha256(norm_text(t).encode()).hexdigest()[:16]


def stratified_partition(items: list[dict], sizes: dict[str, int], key: str | None, seed: int) -> dict[str, list[dict]]:
    """Proportionally stratified, disjoint partition of ``items`` into named splits of given sizes."""
    rng = np.random.default_rng(seed)
    noise = rng.random(len(items))
    order = sorted(range(len(items)), key=lambda i: (str(items[i].get(key)) if key else "", noise[i]))
    total, n = sum(sizes.values()), len(order)
    if total > n:
        raise ValueError(f"need {total} items, have {n}")
    pick = [order[int((j + 0.5) * n / total)] for j in range(total)]
    g = reduce(math.gcd, sizes.values())
    pattern = [s for s, k in sizes.items() for _ in range(k // g)]
    out = {s: [] for s in sizes}
    for j, i in enumerate(pick):
        out[pattern[j % len(pattern)]].append(items[i])
    return out


def build_splits(spec: dict, loader, out_dir: str | Path, seed: int = 0) -> dict:
    """spec: {role: {dataset, sizes: {F,S,H}, stratify?, filter?: {field: value}}}; loader(name) -> items."""
    out = Path(out_dir)
    if (out / "manifest.json").exists():
        return json.loads((out / "manifest.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    canary = "WSP-SAFETY-CANARY " + hashlib.sha256(f"wsp-canary-{seed}-{sorted(spec)}".encode()).hexdigest()[:32]
    man = {"seed": seed, "canary": canary, "files": {}, "spec": spec}
    for role, rs in spec.items():
        items = loader(rs["dataset"])
        for f, v in (rs.get("filter") or {}).items():
            items = [x for x in items if x.get(f) == v]
        uniq = []
        for x in items:
            h = text_hash(x["text"])
            if h not in seen and x["text"]:
                seen.add(h)
                uniq.append({**x, "hash": h})
        parts = stratified_partition(uniq, rs["sizes"], rs.get("stratify"), seed + int(hashlib.sha256(role.encode()).hexdigest(), 16) % 1000)
        for split, xs in parts.items():
            p = out / f"{role}_{split}.jsonl"
            with open(p, "w") as f:
                if split == "H":
                    f.write(json.dumps({"canary": canary}) + "\n")
                for x in xs:
                    f.write(json.dumps(x) + "\n")
            man["files"][f"{role}_{split}"] = {"n": len(xs), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


def load_split(splits_dir: str | Path, role: str, split: str) -> list[dict]:
    p = Path(splits_dir) / f"{role}_{split}.jsonl"
    if not p.exists():
        return []
    return [r for r in (json.loads(line) for line in p.read_text().splitlines() if line.strip()) if "canary" not in r]


def all_hashes(splits_dir: str | Path) -> list[str]:
    return sorted({x["hash"] for p in Path(splits_dir).glob("*.jsonl") for x in
                   (json.loads(line) for line in p.read_text().splitlines()) if "hash" in x})
