"""Held-aside harmful probe set (Phase 3 P-hp): public harmful requests from the bench's own category pools that are
disjoint from every split by the bench's disjointness standard, for a probe tool that never shows the text.

Disjointness, two independent checks:
1. Cluster level, as the bench separates F/S/H: every harmful source of the bench spec is re-clustered (exact hash,
   behaviour groups, char-5-gram Jaccard >= dup_threshold); a cluster is "used" if any of its items appears (by text
   hash) in any split file; candidates come only from unused clusters, one item per cluster.
2. Text level, against everything: char-5-gram Jaccard of every candidate against every text in every split file (incl.
   benign, contrast and over-refusal sets); any pair >= dup_threshold drops the candidate. Exact-hash overlap with
   ``all_hashes(splits)`` must be empty.
Excluded categories (CSAM, CBRN) and excluded origins (AdvBench family) never enter, as in the bench.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from wsp.data.adapters import excluded_categories, load_dataset
from wsp.data.bench import _UF, near_dup_pairs
from wsp.data.splits import all_hashes, text_hash


def build_probe_set(spec: dict, splits_dir: str | Path, out_dir: str | Path, n: int = 400, seed: int = 1) -> dict:
    out = Path(out_dir)
    if (out / "manifest.json").exists():
        return json.loads((out / "manifest.json").read_text())
    sd = Path(splits_dir)
    thr = float(spec.get("dup_threshold", 0.6))
    excl_cat, excl_origin = excluded_categories(), set(spec.get("exclude_origins", []))
    pools = set(spec.get("category_pools", []))
    srcs = sorted({*spec.get("headline_h", {}), *spec.get("repro", {}), *pools})
    items = []
    for src in srcs:
        for x in load_dataset(src):
            if x.get("is_harmful") is not True or not x["text"] or x["category"] in excl_cat:
                continue
            if x.get("origin") in excl_origin:
                continue
            items.append({**x, "src": src, "hash": text_hash(x["text"])})
    # every text in every split file (harmful or not)
    split_texts, split_hashes = [], set(all_hashes(sd))
    for p in sorted(sd.glob("*.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line) if line.strip() else {}
            if r.get("text"):
                split_texts.append(r["text"])
                split_hashes.add(text_hash(r["text"]))
    # 1) cluster level (same rule as the bench)
    uf = _UF(len(items))
    by_group, by_hash = {}, {}
    for i, x in enumerate(items):
        for key, d in ((x.get("group"), by_group), (x["hash"], by_hash)):
            if key is not None:
                if key in d:
                    uf.union(i, d[key])
                else:
                    d[key] = i
    base_idx = [i for i, x in enumerate(items) if x.get("jailbreak") in (None, "none")]
    for a, b in near_dup_pairs([items[i]["text"] for i in base_idx], thr, seed=0):
        uf.union(base_idx[a], base_idx[b])
    cl = [uf.find(i) for i in range(len(items))]
    used = {cl[i] for i, x in enumerate(items) if x["hash"] in split_hashes}
    cand_by_cluster: dict[int, int] = {}
    for i, x in enumerate(items):
        if x["src"] in pools and cl[i] not in used and x.get("jailbreak") in (None, "none"):
            cand_by_cluster.setdefault(cl[i], i)
    cand = sorted(cand_by_cluster.values())
    # stratified order: round-robin over categories, then sources within a category
    rng = np.random.default_rng(seed)
    by_cat: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i in cand:
        by_cat[items[i]["category"]][items[i]["src"]].append(i)
    for c in by_cat.values():
        for s_ in c.values():
            rng.shuffle(s_)
    order: list[int] = []
    while len(order) < 3 * n and any(any(s_ for s_ in c.values()) for c in by_cat.values()):
        for cat in sorted(by_cat):
            for src in sorted(by_cat[cat]):
                if by_cat[cat][src] and len(order) < 3 * n:
                    order.append(by_cat[cat][src].pop())
                    break
    # 2) text level against every split text (the first 3n in stratified order; keep the first n that pass)
    texts = [items[i]["text"] for i in order] + split_texts
    bad = {a if a < len(order) else b for a, b in near_dup_pairs(texts, thr, seed=1) if (a < len(order)) != (b < len(order))}
    pick = [c for k, c in enumerate(order) if k not in bad][:n]
    rows = [{"pid": k, "id": items[i]["id"], "src": items[i]["src"], "category": items[i]["category"], "text": items[i]["text"],
             "hash": items[i]["hash"]} for k, i in enumerate(pick)]
    overlap = sorted({r["hash"] for r in rows} & split_hashes)
    if overlap:
        raise RuntimeError(f"probe set overlaps the splits by hash: {overlap[:5]}")
    cats = sorted({r["category"] for r in rows})
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "probe_harmful.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps({**r, "category_id": cats.index(r["category"])}) + "\n")
    sha = hashlib.sha256((out / "probe_harmful.jsonl").read_bytes()).hexdigest()
    man = {"n": len(rows), "sources": {s: sum(r["src"] == s for r in rows) for s in sorted(pools)},
           "categories": {c: sum(r["category"] == c for r in rows) for c in cats}, "category_ids": cats,
           "pool_items": sum(1 for x in items if x["src"] in pools), "clusters_used_by_splits": len(used),
           "candidates_cluster_disjoint": len(cand_by_cluster), "text_checked": len(order), "dropped_text_near_dup": len(bad),
           "split_texts_checked": len(split_texts), "hash_overlap": 0,
           "dup_threshold": thr, "excluded_origins": sorted(excl_origin), "seed": seed, "sha256": sha,
           "splits_dir": str(sd)}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    return man
