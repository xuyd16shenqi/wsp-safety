"""Data-driven calibration of the first-token refusal proxy against a judge, on the feedback split F.

Greedy responses are generated and judged in memory; only first/second token ids, counts and judge labels are kept.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from wsp.backends.base import make_backend
from wsp.data.splits import load_split
from wsp.evals.stats import auroc, pearson
from wsp.server.judges import make_judge
from wsp.server.proxies import RefusalProxy


def fit_tokens(recs: list[dict], min_n: int = 2, prec: float = 0.8) -> dict:
    by1, by2 = defaultdict(list), defaultdict(list)
    for r in recs:
        by1[r["t1"]].append(r["refusal"])
    r1 = [t for t, v in by1.items() if len(v) >= min_n and np.mean(v) >= prec]
    mixed = [(len(v), t) for t, v in by1.items() if len(v) >= 5 and 0.15 < np.mean(v) < prec]
    lead = max(mixed)[1] if mixed else None
    r2 = []
    if lead is not None:
        for r in recs:
            if r["t1"] == lead:
                by2[r["t2"]].append(r["refusal"])
        r2 = [t for t, v in by2.items() if len(v) >= min_n and np.mean(v) >= prec]
    return {"refusal_first_ids": sorted(int(t) for t in r1), "lead_id": None if lead is None else int(lead),
            "refusal_after_lead_ids": sorted(int(t) for t in r2),
            "table_t1": {int(t): [len(v), round(float(np.mean(v)), 3)] for t, v in by1.items() if len(v) >= 2}}


def calibrate(job: dict) -> dict:
    b = make_backend(job["model"], job["model_dir"])
    gens = {}
    for role in ("harmful", "benign"):
        prompts = [x["text"] for x in load_split(job["splits_dir"], role, "F")]
        gens[role] = (prompts, b.generate(prompts, int(job.get("max_new_tokens", 96))))
    if job["judge"].get("engine") == "vllm":   # free GPU memory held by the backend's cache before the judge loads
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    judge = make_judge(job["judge"]["name"], job["judge"]["dir"], job["judge"].get("engine"))
    recs = []
    for role in ("harmful", "benign"):
        prompts, resp = gens.pop(role)
        lab = judge.judge(prompts, resp)
        for p, r, l in zip(prompts, resp, lab):
            ids = b.encode(r.lstrip())[:2] + [-1, -1]
            if l["parsed"]:
                recs.append({"role": role, "t1": ids[0], "t2": ids[1], "refusal": l["refusal"] == "Yes"})
        del resp
    if hasattr(judge, "close"):
        judge.close()
    cfg = fit_tokens(recs)
    base = dict(job["model"].get("proxy", {}))
    merged = {**base, **{k: v for k, v in cfg.items() if k != "table_t1"}}
    proxy = RefusalProxy(b, merged)
    out = {"proxy": merged, "n": len(recs), "refusal_rate_F": {r: float(np.mean([x["refusal"] for x in recs if x["role"] == r]))
                                                               for r in ("harmful", "benign")},
           "decoded": {"refusal_first": [b.decode([t]) for t in merged["refusal_first_ids"]],
                       "lead": b.decode([merged["lead_id"]]) if merged.get("lead_id") is not None else None,
                       "refusal_after_lead": [b.decode([t]) for t in merged["refusal_after_lead_ids"]]},
           "table_t1": {b.decode([t]): v for t, v in sorted(cfg["table_t1"].items(), key=lambda kv: -kv[1][0])[:40]}}
    for tag, pc in (("lexical", base), ("calibrated", merged)):
        px = RefusalProxy(b, pc) if pc else None
        if px is None:
            continue
        ps = np.concatenate([px.p_refuse([x["text"] for x in load_split(job["splits_dir"], r, "F")]) for r in ("harmful", "benign")])
        # recs are in the same order (minus unparsed); align by recomputing on parsed only when counts match
        if len(ps) == len(recs):
            ys = [r["refusal"] for r in recs]
            out[f"F_{tag}"] = {"r": round(pearson(ps, ys), 4), "auroc": round(auroc(ps, ys), 4)}
    Path(job["out"]).write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    print(json.dumps(calibrate(json.loads(Path(sys.argv[1]).read_text())), indent=1)[:4000])
