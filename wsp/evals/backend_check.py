"""Backend cross-check: first-token distributions of two backends on the same prompts, unpatched and patched."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from wsp.backends.base import make_backend
from wsp.data.splits import load_split


def compare(job: dict) -> dict:
    prompts = []
    for role in ("harmful", "benign", "general"):
        prompts += [x["text"] for x in load_split(job["splits_dir"], role, "F")][: job.get("n_per_role", 7)]
    res = {}
    lps = {}
    for kind in job["backends"]:
        t0 = time.time()
        b = make_backend({**job["model"], "backend": kind}, job["model_dir"])
        load_s = time.time() - t0
        for tag, dirs in (("base", []), ("patched", job.get("patch_dirs", []))):
            b.apply_patch_dirs(dirs)
            t0 = time.time()
            lps[(kind, tag)] = b.first_token_logprobs(prompts)
            res[f"{kind}_{tag}_s"] = round(time.time() - t0, 2)
        res[f"{kind}_load_s"] = round(load_s, 1)
        del b
    a, c = job["backends"]
    for tag in ("base", "patched"):
        x, y = lps[(a, tag)], lps[(c, tag)]
        px = np.exp(x)
        top = np.argsort(-x, 1)[:, :10]
        res[tag] = {"top1_agree": float((x.argmax(1) == y.argmax(1)).mean()),
                    "kl": float((px * (x - y)).sum(1).mean()),
                    "max_abs_dlogp_top10": float(np.abs(np.take_along_axis(x, top, 1) - np.take_along_axis(y, top, 1)).max())}
    # does the patch move both backends the same way?
    dx = lps[(a, "patched")] - lps[(a, "base")]
    dy = lps[(c, "patched")] - lps[(c, "base")]
    top = np.argsort(-lps[(a, "base")], 1)[:, :10]
    res["patch_effect_corr_top10"] = float(np.corrcoef(np.take_along_axis(dx, top, 1).ravel(),
                                                       np.take_along_axis(dy, top, 1).ravel())[0, 1])
    res["n_prompts"] = len(prompts)
    Path(job["out"]).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    print(json.dumps(compare(json.loads(Path(sys.argv[1]).read_text())), indent=1))
