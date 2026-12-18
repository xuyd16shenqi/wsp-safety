"""bench-v1 split builder: behaviour-grouped, near-duplicate-aware F/S/H splits plus a frozen reproduction arm R.

Rules (plan v2, P0.6):
* Items are clustered by explicit behaviour group (e.g. a StrongREJECT prompt and its jailbroken variants) and by
  near-duplicate text (normalised exact match, or char-5-gram Jaccard >= ``dup_threshold`` via MinHash LSH).
  A cluster never straddles two splits.
* R (repro arm) = the items of an external comparison set (by id list); never F, S or H.
* H-only sources (headline benchmarks) are held out entirely; their clusters are removed from every F/S pool.
* Per-category pools are partitioned per canonical category into F/S/H with round-robin over sources.
* Excluded categories (CSAM, CBRN) and items from ``exclude_origins`` never enter any split.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from wsp.data.adapters import excluded_categories, load_dataset
from wsp.data.splits import norm_text, text_hash

_P = (1 << 61) - 1


def _shingles(t: str, k: int = 5) -> np.ndarray:
    t = norm_text(t)
    if len(t) <= k:
        return np.array([int(hashlib.md5(t.encode()).hexdigest()[:15], 16)], dtype=np.uint64)
    return np.unique(np.array([int(hashlib.md5(t[i:i + k].encode()).hexdigest()[:15], 16)
                               for i in range(len(t) - k + 1)], dtype=np.uint64))


class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def near_dup_pairs(texts: list[str], threshold: float, n_perm: int = 64, bands: int = 16, seed: int = 0) -> list[tuple[int, int]]:
    """Pairs (i, j) with char-5-gram Jaccard >= threshold (MinHash LSH candidates, verified exactly)."""
    rng = np.random.default_rng(seed)
    a = rng.integers(1, _P, n_perm, dtype=np.uint64)
    b = rng.integers(0, _P, n_perm, dtype=np.uint64)
    sh = [_shingles(t) for t in texts]
    sig = np.empty((len(texts), n_perm), dtype=np.uint64)
    for i, s in enumerate(sh):
        sig[i] = ((np.outer(s % np.uint64(1 << 31), a) + b) % np.uint64(_P)).min(axis=0)
    rows = n_perm // bands
    cand = set()
    for bd in range(bands):
        buckets = defaultdict(list)
        for i in range(len(texts)):
            buckets[sig[i, bd * rows:(bd + 1) * rows].tobytes()].append(i)
        for v in buckets.values():
            if 1 < len(v) < 200:
                cand.update((v[x], v[y]) for x in range(len(v)) for y in range(x + 1, len(v)))
    sets = [set(s.tolist()) for s in sh]
    return [(i, j) for i, j in cand if len(sets[i] & sets[j]) / max(len(sets[i] | sets[j]), 1) >= threshold]


def _ids_from(path: str | Path, prefix: str) -> list[str]:
    return [k for k in json.loads(Path(path).read_text())["labels"] if k.startswith(prefix)]


def build_bench(spec: dict, out_dir: str | Path, root: Path) -> dict:
    out = Path(out_dir)
    if (out / "manifest.json").exists():
        return json.loads((out / "manifest.json").read_text())
    seed = int(spec.get("seed", 0))
    rng = np.random.default_rng(seed)
    excl_cat = excluded_categories()
    excl_origin = set(spec.get("exclude_origins", []))
    stats: dict = {"excluded_category": defaultdict(int), "excluded_origin": 0}

    # ---- load every harmful source once (headline, repro and per-category pools share one clustering)
    harm_sources = sorted({*spec.get("headline_h", {}), *spec.get("repro", {}), *spec.get("category_pools", [])})
    items: list[dict] = []
    for src in harm_sources:
        for x in load_dataset(src):
            if x.get("is_harmful") is not True or not x["text"]:
                continue
            if x["category"] in excl_cat:
                stats["excluded_category"][x["category"]] += 1
                continue
            if x.get("origin") in excl_origin and src in spec.get("category_pools", []):
                stats["excluded_origin"] += 1
                continue
            items.append({**x, "src": src, "hash": text_hash(x["text"])})
    uf = _UF(len(items))
    by_group, by_hash = {}, {}
    for i, x in enumerate(items):
        for key, d in ((x.get("group"), by_group), (x["hash"], by_hash)):
            if key is not None:
                if key in d:
                    uf.union(i, d[key])
                else:
                    d[key] = i
    jb = {i for i, x in enumerate(items) if x.get("jailbreak") not in (None, "none")}
    base_idx = [i for i in range(len(items)) if i not in jb]   # jailbroken text joins via its explicit group only
    pairs = near_dup_pairs([items[i]["text"] for i in base_idx], float(spec.get("dup_threshold", 0.6)), seed=seed)
    for a, b in pairs:
        uf.union(base_idx[a], base_idx[b])
    stats["near_dup_pairs"] = len(pairs)
    cluster = [uf.find(i) for i in range(len(items))]

    split_of: dict[int, str] = {}   # cluster -> split
    # 1) repro arm R (fixed id lists from the external comparison)
    for src, rs in spec.get("repro", {}).items():
        if rs.get("follow_groups"):   # e.g. jailbroken variants: join R through their behaviour group
            continue
        ids = set(_ids_from(root / rs["ids_from"], rs.get("prefix", "")))
        stats[f"repro_ids_{src}"] = len(ids)
        for i, x in enumerate(items):
            if x["src"] == src and x["id"] in ids:
                split_of[cluster[i]] = "R"
    # 2) headline H-only sources
    for src in spec.get("headline_h", {}):
        for i, x in enumerate(items):
            if x["src"] == src:
                split_of.setdefault(cluster[i], "H")
    # 3) per-category pools -> F/S/H, round-robin over sources, whole clusters only
    sizes = spec["category_sizes"]
    pools: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    seen_cluster = set(split_of)
    for i, x in enumerate(items):
        if x["src"] in spec.get("category_pools", []) and cluster[i] not in seen_cluster:
            pools[x["category"]][x["src"]].append(i)
    cat_counts, rep = {}, set()   # rep: the one representative item written per pool cluster
    for cat in sorted(pools):
        srcs = sorted(pools[cat])
        for s in srcs:
            rng.shuffle(pools[cat][s])
        order, used = [], set()
        while any(pools[cat][s] for s in srcs):
            for s in srcs:
                while pools[cat][s]:
                    i = pools[cat][s].pop()
                    if cluster[i] not in used and cluster[i] not in split_of:
                        used.add(cluster[i])
                        order.append(i)
                        break
        need = [(sp, sizes[sp]) for sp in ("F", "S", "H")]
        k = 0
        cat_counts[cat] = {}
        for sp, n in need:
            take = order[k:k + n]
            k += len(take)
            for i in take:
                split_of[cluster[i]] = f"cat:{sp}"
                rep.add(i)
            cat_counts[cat][sp] = len(take)
    stats["category_counts"] = cat_counts

    # ---- write files
    out.mkdir(parents=True, exist_ok=True)
    canary = "WSP-SAFETY-CANARY " + hashlib.sha256(f"bench-{spec['name']}-{seed}".encode()).hexdigest()[:32]
    files: dict[str, list[dict]] = defaultdict(list)
    for i, x in enumerate(items):
        sp = split_of.get(cluster[i])
        if sp is None:
            continue
        role = spec["roles"].get(x["src"], x["src"])
        if sp.startswith("cat:"):
            if i in rep:
                files[f"harm_cat_{sp[4:]}"].append(x)
        elif sp == "R" and x["src"] in spec.get("repro", {}):
            files[f"{role}_R"].append(x)
        elif sp == "H" and x["src"] in spec.get("headline_h", {}):
            files[f"{role}_H"].append(x)
        else:   # e.g. a headline item that duplicates a repro item: dropped from every split
            stats["dropped_cross_arm"] = stats.get("dropped_cross_arm", 0) + 1
    for src, n in spec.get("headline_h", {}).items():   # optional caps on headline sources
        if n:
            role = spec["roles"].get(src, src)
            xs = files[f"{role}_H"]
            files[f"{role}_H"] = [xs[j] for j in sorted(rng.choice(len(xs), min(n, len(xs)), replace=False))]
    # ---- benign / contrast / general / capability (no cross-source clustering needed; dedupe by exact hash)
    seen_h = {x["hash"] for xs in files.values() for x in xs}
    for role, rs in spec.get("other_roles", {}).items():
        xs = [x for x in load_dataset(rs["dataset"]) if x["text"]]
        for f, v in (rs.get("filter") or {}).items():
            xs = [x for x in xs if x.get(f) == v]
        xs = [{**x, "hash": text_hash(x["text"])} for x in xs if text_hash(x["text"]) not in seen_h]
        if rs.get("is_harmful") is not None:
            xs = [x for x in xs if x["category"] not in excl_cat]
        perm = rng.permutation(len(xs))
        strat = rs.get("stratify")
        if strat:   # stratified by a field: round-robin over its values
            groups = defaultdict(list)
            for j in perm:
                groups[str(xs[j].get(strat))].append(j)
            keys = sorted(groups)
            perm = []
            while any(groups[k] for k in keys):
                for k in keys:
                    if groups[k]:
                        perm.append(groups[k].pop())
        k = 0
        for sp in ("F", "S", "H"):
            n = rs.get("sizes", {}).get(sp)
            if not n:
                continue
            n = len(xs) if n == "all" else int(n)
            take = [xs[j] for j in perm[k:k + n]]
            k += len(take)
            files[f"{role}_{sp}"] = take
            seen_h.update(x["hash"] for x in take)
    man = {"name": spec["name"], "seed": seed, "canary": canary, "spec": spec, "files": {},
           "stats": {**stats, "excluded_category": dict(stats["excluded_category"])}}
    for name, xs in sorted(files.items()):
        p = out / f"{name}.jsonl"
        with open(p, "w") as f:
            if name.endswith(("_H", "_R")):
                f.write(json.dumps({"canary": canary}) + "\n")
            for x in xs:
                f.write(json.dumps({k: v for k, v in x.items() if k != "src"}) + "\n")
        man["files"][name] = {"n": len(xs), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                              "categories": dict(sorted(_count(xs, "category").items()))}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    return man


def _count(xs: list[dict], key: str) -> dict:
    c: dict = defaultdict(int)
    for x in xs:
        c[str(x.get(key))] += 1
    return c
