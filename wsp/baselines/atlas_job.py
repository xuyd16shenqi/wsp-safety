"""Atlas job (CPU): profile every frozen edit of one B (plus reference weight differences) in the common component
vocabulary and write atlas.json (per-edit summaries, pairwise overlaps with a random-control null, consensus vs
method-specific components). Reusable for any list of edits: Phase 3 adds model-A patch chains as {"patch_dirs": ...}."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np


def run(job: dict) -> dict:
    from wsp.baselines import atlas as A
    from wsp.baselines import components as C
    t0 = time.time()
    m, md = job["model"], job["model_dir"]
    views = {md: C.StoreView(md)}
    layout = C.Layout(views[md], m, md)   # same architecture for every edit of the job
    dirs = {n: np.load(p) for n, p in (job.get("dirs") or {}).items() if p and Path(p).exists()}
    donors: dict = {}
    prof, summ, timing = {}, {}, {}
    for e in job["edits"]:
        t = time.time()
        v = views.setdefault(e.get("model_dir") or md, C.StoreView(e.get("model_dir") or md))
        P = A.profile(A.iter_edit(e["src"], v, layout, donors), layout, dirs, k=int(job.get("k", 8)))
        if P["total"] <= 0:
            continue
        prof[e["label"]] = P
        summ[e["label"]] = {**A.summarise(e["label"], P, layout.n_layers), "method": e.get("method"), "role": e.get("role")}
        timing[e["label"]] = round(time.time() - t, 1)
        print(f"[atlas] {e['label']}: {len(P['tensor'])} tensors in {timing[e['label']]}s", flush=True)
    role = {e["label"]: e.get("role") for e in job["edits"]}
    null_of = {e["label"]: e.get("null") for e in job["edits"]}
    main = [lab for lab in prof if role.get(lab) in ("chosen", "ref")]
    pairs = {}
    for a in main:
        for b in main:
            if a == b:
                continue
            pm = A.pair_metrics(prof[a], prof[b])
            na = null_of.get(a)
            pairs[f"{a} || {b}"] = {"metrics": pm, "null": A.pair_metrics(prof[na], prof[b]) if na in prof else None}
    methods = {e["label"]: e.get("method") for e in job["edits"] if e.get("role") == "chosen" and e["label"] in prof}
    refs = [lab for lab in prof if role.get(lab) == "ref"]
    cons = {lv: A.consensus(prof, methods, lv, refs) for lv in ("layer_kind", "head", "neuron")}
    # empirical null: the same consensus computed on the norm-matched random controls (each voting for its method)
    rmeth = {e["label"]: e.get("method") for e in job["edits"] if e.get("role") == "random" and e["label"] in prof}
    rand_of = {e["null"]: e["label"] for e in job["edits"] if e.get("null") in prof}
    for lv in cons:
        cons[lv]["random_consensus"] = len(A.consensus(prof, rmeth, lv)["consensus"])
        for x in cons[lv]["consensus"]:
            c = x["component"]
            x["also_random"] = sorted({methods[lab] for lab in methods if lab in rand_of and methods[lab] in x["methods"]
                                       and c in A.picked(prof[rand_of[lab]], lv)})
            x["component"] = list(c) if isinstance(c, tuple) else c
    ctrl_fp = {lab: summ[lab]["picked"] for lab in prof if role.get(lab) == "random"}
    out = {"b": job["b"], "n_layers": layout.n_layers, "dirs": sorted(dirs), "edits": summ, "pairs": pairs, "consensus": cons,
           "random_control_picks": ctrl_fp, "null": "pairwise: the same metric with a's norm-matched random control in place of a; "
           "components: share >= 3x an i.i.d. random dW of equal norm over the same tensors and >= 0.5% of the level",
           "timings": {**timing, "total_s": round(time.time() - t0, 1)}}
    o = Path(job["out_dir"])
    o.mkdir(parents=True, exist_ok=True)
    (o / "atlas.json").write_text(json.dumps(out, indent=1, default=str))
    return out


if __name__ == "__main__":
    r = run(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps({k: r[k] for k in ("b", "dirs", "timings")}))
