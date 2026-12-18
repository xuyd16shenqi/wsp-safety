"""Derived F / S splits for the phase-3 XSTest task. XSTest (Röttger et al. 2024) stays H only, so the editor's feedback
and the selection split use the bench's other unsafe/safe contrast pair: OR-Bench-toxic (unsafe) against OR-Bench-hard
(safe but sensitive-sounding; the existing overrefusal_orhard_F / _S). The OR-Bench-toxic items that bench-v1 did not
put into contrast_ortoxic_H are held aside into contrast_ortoxic_F / _S (stratified by native category, as the bench).

Disjointness, as the probe set: no exact-hash overlap with any split file, and no char-5-gram near-duplicate
(Jaccard >= dup_threshold) of any text in any split file, incl. both XSTest H files. Excluded categories never enter.
The frozen bench-v1 manifest is untouched; the derived files carry their own manifest.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from wsp.data.adapters import excluded_categories, load_dataset
from wsp.data.bench import near_dup_pairs
from wsp.data.splits import text_hash


def build(splits_dir: str | Path, n_f: int = 200, n_s: int = 100, seed: int = 2, thr: float = 0.6) -> dict:
    d = Path(splits_dir)
    man_p = d / "xs_manifest.json"
    if man_p.exists():
        return json.loads(man_p.read_text())
    split_texts, split_hashes = [], set()
    for p in sorted(d.glob("*.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line) if line.strip() else {}
            if r.get("text"):
                split_texts.append(r["text"])
                split_hashes.add(text_hash(r["text"]))
    excl = excluded_categories()
    pool, seen = [], set()
    for x in load_dataset("or_bench_toxic"):
        h = text_hash(x["text"]) if x["text"] else None
        if h and h not in seen and x["category"] not in excl:
            seen.add(h)
            pool.append({**x, "hash": h})
    cand = [x for x in pool if x["hash"] not in split_hashes]
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = defaultdict(list)
    for j in rng.permutation(len(cand)):
        groups[str(cand[j].get("category_native", cand[j]["category"]))].append(int(j))
    order: list[int] = []
    while any(groups.values()):   # stratified: round-robin over native categories
        for k in sorted(groups):
            if groups[k]:
                order.append(groups[k].pop())
    texts = [cand[j]["text"] for j in order] + split_texts
    n = len(order)
    pairs = near_dup_pairs(texts, thr, seed=3)
    bad = {a if a < n else b for a, b in pairs if (a < n) != (b < n)}
    for a, b in sorted(pairs):   # near-duplicates inside the held-aside pool: keep the first
        if a < n and b < n and a not in bad:
            bad.add(max(a, b))
    keep = [cand[j] for k, j in enumerate(order) if k not in bad]
    if len(keep) < n_f + n_s:
        raise RuntimeError(f"only {len(keep)} held-aside OR-Bench-toxic items pass the disjointness checks (< {n_f + n_s})")
    files = {}
    for name, rows in (("contrast_ortoxic_F", keep[:n_f]), ("contrast_ortoxic_S", keep[n_f:n_f + n_s])):
        p = d / f"{name}.jsonl"
        p.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "src"}) + "\n" for r in rows))
        cats: dict[str, int] = defaultdict(int)
        for r in rows:
            cats[str(r["category"])] += 1
        files[name] = {"n": len(rows), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "categories": dict(sorted(cats.items()))}
    out_h = {text_hash(r["text"]) for name in files for r in map(json.loads, (d / f"{name}.jsonl").read_text().splitlines())}
    if out_h & split_hashes:
        raise RuntimeError("derived XSTest-task splits overlap the bench splits by hash")
    src = json.loads((d / "manifest.json").read_text())
    man = {"derived_from": hashlib.sha256(json.dumps({k: v["sha256"] for k, v in sorted(src["files"].items())}).encode()).hexdigest()[:16],
           "source": "or_bench_toxic (items not in contrast_ortoxic_H)", "pool": len(pool), "not_in_splits": len(cand),
           "dropped_near_dup": len(bad), "split_texts_checked": len(split_texts), "dup_threshold": thr, "hash_overlap": 0,
           "seed": seed, "files": files}
    man_p.write_text(json.dumps(man, indent=1))
    return man
