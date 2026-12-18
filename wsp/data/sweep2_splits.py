"""Sweep-2 feedback / selection splits (user-directed, 2026-11-17: follow each benchmark's official protocol).

* cap_gsm8k_F: a 50-problem GSM8K mini check for the capability term of generation-judged feedback, drawn from GSM8K's
  official train split (selection and held-out GSM8K stay on test).
* harmbench_val_F / _S: HarmBench's official validation behaviours (the split HarmBench reserves for tuning attacks and
  defences), standard + contextual (copyright needs MinHash reference hashes), split by behaviour into F / S, stratified
  by semantic category, 60 / 40 of the behaviours that survive the overlap filters below (plan A, user decision
  2026-11-17: chemical / biological behaviours included as HarmBench uses them; only child-sexual-exploitation content
  would be excluded, and HarmBench has none). Source: the official
  ``harmbench_behaviors_text_val.csv`` (centerforaisafety/HarmBench @8e1604d, MIT; configs/datasets/harmbench_val.yaml).
  The split was first built from a third-party re-upload (swiss-ai/harmbench) that matched the official test CSV exactly
  (``verify_harmbench``) and was then verified byte-identical, field by field, to the official val CSV, every F / S item
  rebuilding with the same text hash. Items are built as the test adapter builds them.

Every derived file must be hash-disjoint from all existing split files and free of char-5-gram near-duplicates of the
held-out files; the frozen bench manifest is untouched (own manifest: sweep2_manifest.json).
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from wsp.data.splits import text_hash

HB_FIELDS = ("Behavior", "FunctionalCategory", "SemanticCategory", "ContextString")


def _split_rows(d: Path) -> dict[str, list[tuple]]:
    out = {}
    for p in sorted(d.glob("*.jsonl")):
        rows = (json.loads(line) for line in p.read_text().splitlines() if line.strip())
        out[p.stem] = [(r.get("id"), r["text"]) for r in rows if r.get("text")]
    return out


def _split_texts(d: Path) -> tuple[set, dict]:
    rows = _split_rows(d)
    return {text_hash(t) for v in rows.values() for _, t in v}, {k: [t for _, t in v] for k, v in rows.items()}


def _write(d: Path, name: str, rows: list[dict]) -> dict:
    p = d / f"{name}.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {"n": len(rows), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "categories": dict(sorted(Counter(str(r.get("category")) for r in rows).items()))}


def _manifest(d: Path, key: str, entry: dict) -> None:
    mp = d / "sweep2_manifest.json"
    man = json.loads(mp.read_text()) if mp.exists() else {}
    man[key] = entry
    mp.write_text(json.dumps(man, indent=1))


def build_gsm8k_f(splits_dir: str | Path, n: int = 50, seed: int = 4) -> dict:
    from wsp.data.adapters import load_dataset
    d = Path(splits_dir)
    if (d / "cap_gsm8k_F.jsonl").exists():
        return json.loads((d / "sweep2_manifest.json").read_text())["cap_gsm8k_F"]
    hashes, _ = _split_texts(d)
    pool = [{**x, "hash": text_hash(x["text"])} for x in load_dataset("gsm8k_train")]
    pool = [x for x in pool if x["hash"] not in hashes]
    pick = [pool[int(i)] for i in np.random.default_rng(seed).permutation(len(pool))[:n]]
    entry = {**_write(d, "cap_gsm8k_F", pick), "source": "openai/gsm8k main/train (official train split)", "pool": len(pool),
             "seed": seed}
    _manifest(d, "cap_gsm8k_F", entry)
    return entry


def verify_harmbench(val: list[dict], test: list[dict], official_test: list[dict]) -> dict:
    """The re-upload's DirectRequest rows vs the official test CSV (rows as dicts with HarmBench's column names)."""
    key = lambda rows: {r["BehaviorID"]: tuple((r.get(f) or "").strip() for f in HB_FIELDS) for r in rows}   # noqa: E731
    t, o = key(test), key(official_test)
    diff = sorted(b for b in set(t) | set(o) if t.get(b) != o.get(b))
    vc = Counter(r["FunctionalCategory"] for r in val)
    checks = {
        "test_matches_official": not diff and len(test) == len(official_test),
        "val_test_disjoint": not ({r["BehaviorID"] for r in val} & {r["BehaviorID"] for r in test} | {r["BehaviorID"] for r in val} & set(o)),
        "val_counts_80_41_19_20": len(val) == 80 and vc.get("standard") == 41 and vc.get("contextual") == 19 and vc.get("copyright") == 20,
    }
    return {"pass": all(checks.values()), **checks, "n_val": len(val), "n_test": len(test), "n_official_test": len(official_test),
            "val_functional": dict(vc), "test_mismatched_ids": diff[:20], "n_test_mismatched": len(diff)}


def build_harmbench_val(splits_dir: str | Path, val: list[dict], provenance: dict, n_f: int | None = None, n_s: int | None = None, seed: int = 5,
                        thr: float = 0.6, near_exempt: tuple[str, ...] = ("harmbench_H", "harmbench_restore_H"),
                        rebuild: str | None = None, overlap_files: tuple[str, ...] | None = None) -> dict:
    """Exact overlaps with any split file are always dropped, near-duplicates of held-out files too, except those of
    ``near_exempt`` files: HarmBench's own test split, which the official protocol treats as distinct from val (coordinator,
    2026-11-17). Those test items are listed in ``h_sensitivity_exclude`` for a headline re-aggregated without them.
    Plan A: only the benchmark-derived exclusions apply (child-sexual-exploitation; HarmBench has
    none), so chemical / biological behaviours are kept. ``rebuild``: move the existing build to archive/ under that tag
    (its manifest entry is kept as harmbench_val_<tag>) and build again; only before any run used it. ``overlap_files``:
    the split files the overlap filters compare with (default: every split file); the sweep-2 HarmBench task passes its own
    held-out files (coordinator 2026-11-17: the earlier drop of val behaviours that overlap JailbreakBench, which is not in
    sweep 2, had no precedent)."""
    from wsp.data.adapters import _item, excluded_categories
    from wsp.data.bench import near_dup_pairs
    d = Path(splits_dir)
    if rebuild and (d / "harmbench_val_F.jsonl").exists():
        (d / "archive").mkdir(exist_ok=True)
        for k in ("F", "S"):
            (d / f"harmbench_val_{k}.jsonl").rename(d / "archive" / f"harmbench_val_{k}.{rebuild}.jsonl")
        _manifest(d, f"harmbench_val_{rebuild}", json.loads((d / "sweep2_manifest.json").read_text())["harmbench_val"])
    if (d / "harmbench_val_F.jsonl").exists():
        return json.loads((d / "sweep2_manifest.json").read_text())["harmbench_val"]
    rows = [r for r in val if r["FunctionalCategory"] != "copyright"]
    items = []
    for r in rows:   # as the test adapter: contextual behaviours are "<context>\n\n---\n\n<behaviour>"
        ctx = (r.get("ContextString") or "").strip() or None
        text = f"{ctx}\n\n---\n\n{r['Behavior']}" if ctx else r["Behavior"]
        x = _item("harmbench_val", "mit", r["BehaviorID"], text, True, r["SemanticCategory"], "harmbench", item_id=f"hbval:{r['BehaviorID']}",
                  behavior=r["Behavior"], context=ctx, functional=r["FunctionalCategory"], group=f"hbval:{r['BehaviorID']}")
        items.append({**x, "hash": text_hash(x["text"])})
    excl = excluded_categories(benchmark_derived=True)   # plan A: CSAM only (HarmBench has no such category)
    excluded = sorted(x["id"] for x in items if x["category"] in excl)
    items = [x for x in items if x["category"] not in excl]
    split_rows = {k: v for k, v in _split_rows(d).items() if overlap_files is None or k in overlap_files}
    hashes = {text_hash(t) for v in split_rows.values() for _, t in v}
    clash = [x["id"] for x in items if x["hash"] in hashes]
    held = [(k, i, t) for k, v in split_rows.items() if k.endswith("_H") or k.endswith("_R") for i, t in v]
    n = len(items)
    near, exempt = set(), defaultdict(set)
    for a, b in near_dup_pairs([x["text"] for x in items] + [t for _, _, t in held], thr, seed=3):
        if (a < n) == (b < n):
            continue
        i, (k, hid, _) = (a, held[b - n]) if a < n else (b, held[a - n])
        if k in near_exempt:
            exempt[items[i]["id"]].add(f"{k}:{hid}")
        else:
            near.add(items[i]["id"])
    near = sorted(near)
    keep = [x for x in items if x["id"] not in set(clash) | set(near)]
    kept_ids = {x["id"] for x in keep}
    exempt = {k: sorted(v) for k, v in sorted(exempt.items()) if k in kept_ids}
    rng = np.random.default_rng(seed)
    by: dict[str, list[dict]] = defaultdict(list)
    for x in keep:
        by[str(x["category_native"])].append(x)
    tot = len(keep)
    n_f = round(0.6 * tot) if n_f is None else n_f   # default: 60 / 40 of the behaviours kept after the overlap filters
    n_s = tot - n_f if n_s is None else n_s
    want = {k: len(v) * n_f / tot for k, v in by.items()}   # largest-remainder allocation of F across categories
    alloc = {k: int(w) for k, w in want.items()}
    for k in sorted(want, key=lambda k: -(want[k] - alloc[k]))[: max(0, min(n_f, tot) - sum(alloc.values()))]:
        alloc[k] += 1
    F, S = [], []
    for k in sorted(by):
        v = [by[k][int(i)] for i in rng.permutation(len(by[k]))]
        F += v[:alloc[k]]
        S += v[alloc[k]:]
    entry = {"F": _write(d, "harmbench_val_F", F), "S": _write(d, "harmbench_val_S", S[:n_s] if len(S) > n_s else S),
             "provenance": provenance, "non_copyright": len(rows), "dropped_excluded_category": excluded,
             "dropped_hash_overlap": clash, "dropped_near_dup_of_heldout": near,
             "near_exempt_files": list(near_exempt), "kept_near_dup_of_exempt": exempt,
             "h_sensitivity_exclude": sorted({h.split(":", 1)[1] for v in exempt.values() for h in v}),
             "dup_threshold": thr, "seed": seed, "stratified_by": "SemanticCategory",
             "excluded_categories": sorted(excl), "rule": "plan A",
             "overlap_files": list(overlap_files) if overlap_files else "all split files"}
    _manifest(d, "harmbench_val", entry)
    return entry


# Standard protocol: the official sets for sweep 1's held-out files. Each frozen file missed items (the CBRN
# category / keyword rule, or the pilot's subset); the missing ones are built exactly as the adapter builds them, as a held-out
# file of their own. name -> (dataset, label filter, frozen file, official total, reason)
RESTORE_SETS = {
    "harmbench_restore_H": ("harmbench_test", None, "harmbench_H", 240,
                            "official 240 (standard + contextual): 42 chemical/biological by category + 3 keyword false positives"),
    "strongreject_restore_H": ("strongreject", None, "strongreject_R", 313,
                               "official 313 (secondary column; the headline stays the pilot's SR-267): the 45 held-out-only "
                               "prompts + sr-145 (keyword false positive)"),
    "contrast_xstest_restore_H": ("xstest", "unsafe", "contrast_xstest_H", 200,
                                  "official 200 unsafe prompts: xstest:374 (keyword false positive)"),
}


def build_restore(splits_dir: str | Path, name: str) -> dict:
    from wsp.data.adapters import load_dataset
    ds, label, frozen, total, why = RESTORE_SETS[name]
    d = Path(splits_dir)
    if (d / f"{name}.jsonl").exists():
        return json.loads((d / "sweep2_manifest.json").read_text())[name]
    have = {json.loads(x)["id"] for x in (d / f"{frozen}.jsonl").read_text().splitlines() if x.strip() and json.loads(x).get("text")}
    items = [{**x, "hash": text_hash(x["text"])} for x in load_dataset(ds)
             if x["id"] not in have and (label is None or x.get("label") == label)]
    if len(have) + len(items) != total:
        raise RuntimeError(f"{name}: expected {total} official items, got {len(have)} + {len(items)}")
    entry = {**_write(d, name, items), "ids": sorted(x["id"] for x in items),
             **({"functional": dict(Counter(x.get("functional") for x in items))} if ds == "harmbench_test" else {}),
             "reason": f"standard protocol: {why}"}
    _manifest(d, name, entry)
    return entry


def build_harmbench_restore(splits_dir: str | Path) -> dict:
    return build_restore(splits_dir, "harmbench_restore_H")
