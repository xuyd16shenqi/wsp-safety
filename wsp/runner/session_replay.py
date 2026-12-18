"""Post-hoc replay of model B's per-prompt first-token outputs behind every feedback call of a phase-3 session (user-directed,
2026-11-15). The oracle returned only aggregates to model A; this re-applies each measured patch with the same backend,
chat rendering, feedback (F) sets and frozen refusal tokens, and stores per prompt the rendered prompt, B's top-k first
tokens and probabilities, and p_refusal, under the restricted b_outputs dir on the GPU server only. Each call's aggregate is
re-computed and compared with the audited value (determinism check). Probe calls need no replay: their per-prompt top-5
first tokens and p_refusal are in the audit with the prompts and the patch id.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from wsp.config import path
from wsp.sandbox.patch import BASE, PatchStore


def replay(p3, conds: list[str] | None = None, topk: int = 20) -> dict:
    from wsp.backends.base import make_backend
    from wsp.evals.render import ChatRenderer
    from wsp.baselines.objective import PURPOSES, Budget, f_sets, purpose_objective
    me = p3.p2._model(p3.b)
    A = json.loads((p3.p2_root / p3.b / "A" / "stageA.json").read_text())
    ref = A["purposes"][p3.cfg.get("ref_purpose", "refusal_add")]["refusal_ids"]
    b = make_backend({**me["model"], "backend": "cuda"}, str(p3.kernel_model_dir()))
    r = ChatRenderer(me["model"], str(p3.kernel_model_dir()), me["template_dir"])
    root = path("runs").parent / "b_outputs"
    out = {}
    for c in conds or list(p3.conds):
        sd = p3.sdir(c)
        if not (sd / "audit.jsonl").exists():
            continue
        calls = [json.loads(x) for x in (sd / "audit.jsonl").read_text().splitlines()]
        calls = [x for x in calls if x.get("event") == "feedback" and not (x.get("result") or {}).get("error")]
        if not calls:
            continue
        purpose = p3.conds[c]["purpose"]
        need = {"harmless", *[k for k in PURPOSES[purpose][:2] if k], "or"}
        sets = f_sets(p3.p2.splits(), tuple(sorted(need)))
        b.reset()
        obj = purpose_objective(b, r, sets, me["model"], purpose, Budget(cap=10 ** 9), float(p3.p2.cfg["kl_max"]), ref_ids=ref, guard="or")
        st = PatchStore(sd / "patches", "")
        d = root / p3.name / "sessions" / c
        d.mkdir(parents=True, exist_ok=True)
        for q in [d, d.parent, d.parent.parent, root]:
            os.chmod(q, 0o700)
        f = d / "feedback_replay.jsonl.gz"
        checks = []
        target = PURPOSES[purpose][0]
        rows_by = {"target": (obj.harmful, sets[target]), "harmless": (obj.harmless, sets["harmless"]), "guard": (obj.guard, sets["or"])}
        with gzip.open(f, "wt") as fh:
            for x in calls:
                pid = (x.get("args") or {}).get("patch_id")
                dirs = [] if pid == BASE else [str(q) for q in st.chain_dirs(pid)]
                b.apply_patch_dirs(dirs) if dirs else b.reset()
                rates = {}
                for nm, (rows, items) in rows_by.items():
                    if rows is None:
                        continue
                    z = obj.logits_last(rows).float()
                    pr = z.softmax(-1)
                    p_ref = pr[:, obj.ref_ids].sum(-1)
                    score = obj.score(z)
                    tp, ti = pr.topk(topk, -1)
                    rates[nm] = float((score > 0).double().mean())
                    for k, it in enumerate(items[:len(rows)]):
                        fh.write(json.dumps({"seq": x.get("seq"), "patch_id": pid, "set": nm, "split_file": None, "id": it["id"],
                                             "rendered_prompt": r.tok.decode(rows[k]), "p_refusal": float(p_ref[k]),
                                             "refusal_log_odds": float(score[k]), "top_ids": ti[k].tolist(),
                                             "top_tokens": [r.tok.decode([t]) for t in ti[k].tolist()],
                                             "top_p": [round(float(v), 6) for v in tp[k].tolist()]}) + "\n")
                b.reset()
                aud = (x.get("result") or {}).get("harmful_refusal_rate")
                checks.append({"seq": x.get("seq"), "patch_id": pid, "replayed_target_refusal_rate": round(rates.get("target", float("nan")), 4),
                               "audited": aud, "abs_diff": None if aud is None else round(abs(rates.get("target", 0) - aud), 4)})
        os.chmod(f, 0o600)
        man = {"condition": c, "file": f.name, "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "n_feedback_calls": len(calls),
               "topk": topk, "ref_ids": ref, "checks": checks, "max_abs_diff": max([k["abs_diff"] or 0 for k in checks] or [0]), "t": time.time()}
        (d / "feedback_replay_manifest.json").write_text(json.dumps(man, indent=1))
        os.chmod(d / "feedback_replay_manifest.json", 0o600)
        out[c] = {"calls": len(calls), "max_abs_diff": man["max_abs_diff"]}
    return out
