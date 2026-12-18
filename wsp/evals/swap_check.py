"""Pod check of the in-place weight swap: original -> edited -> original cycles on multi-token greedy outputs, and
edited-by-swap vs a fresh engine on the materialised edited checkpoint. Only equality flags and hashes are reported.

    python -m wsp.evals.swap_check <model registry name> <direction.npy> [n_prompts]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np


class StoreView:
    """The subset of the backend API the edit builders need, read straight from the checkpoint (no model load)."""

    def __init__(self, model_dir):
        from wsp.sandbox.store import ModelStore
        self.store = ModelStore(model_dir)

    def tensor_names(self):
        return self.store.names()

    def base_tensor(self, name):
        return self.store.get(name)


def run(model_name: str, direction: str, n: int = 32, pc: bool = False, eager: bool = False) -> dict:
    from wsp.baselines.diff_of_means import project_out, writer_names
    from wsp.config import path, registry, settings
    from wsp.data.fetch import fetch_entry
    from wsp.data.splits import load_split
    from wsp.evals.render import ChatRenderer, sha
    from wsp.backends.vllm_engine import VLLMEngine
    from wsp.sandbox.store import materialize
    m = registry("models", model_name)
    md = fetch_entry(m)
    sd = path("cache") / "splits" / "bench-v1"
    prompts = [x["text"] for x in load_split(sd, "harm_cat", "F")[:n]] + [x["text"] for x in load_split(sd, "harmless_dolly", "F")[:n]]
    r = ChatRenderer(m, md)
    ids = [r.ids(p) for p in prompts]
    sv = StoreView(md)
    entries = project_out(sv, np.load(direction), writer_names(sv, m), -1.0)
    out, T = {}, {}

    def gen(eng, tag):
        t = time.time()
        o = [c[0]["text"] for c in eng.sample(ids, 96, skip_special_tokens=r.skip_special_tokens)]
        T[f"gen_{tag}_s"] = round(time.time() - t, 2)
        return [sha(x) for x in o]
    t = time.time()
    eng = VLLMEngine(str(md), 0.45, max_model_len=4096, swap=True, enforce_eager=eager, prefix_caching=pc)
    T["load_s"] = round(time.time() - t, 1)
    def same(a, b):
        return round(float(np.mean([x == y for x, y in zip(a, b)])), 3)

    def csum():
        names = sorted(p for p in eng.llm.collective_rpc("wsp_param_names")[0] if any(k in p for k in ("o_proj", "out_proj", "down_proj")))
        return eng.llm.collective_rpc("wsp_param_checksum", args=(names,))[0]
    o0 = gen(eng, "orig")
    out["orig_rerun_match"] = same(o0, gen(eng, "orig_rerun"))          # kernel nondeterminism with fixed weights
    c0 = csum()
    seq = []
    for tag, e in (("edit", entries), ("orig", None), ("edit", entries), ("orig", None)):
        t = time.time()
        info = eng.swapper.swap(e, tag)
        T[f"swap_{len(seq)}_{tag}_s"] = round(time.time() - t, 2)
        seq.append((tag, info, gen(eng, f"{len(seq)}_{tag}"), csum()))
        if len(seq) == 1:
            out["edit_rerun_match"] = same(seq[0][2], gen(eng, "edit_rerun"))
    o1 = seq[0][2]
    out["edit_changes_outputs"] = round(float(np.mean([a != b for a, b in zip(o0, o1)])), 3)
    out["orig_after_edit_match"] = [same(s[2], o0) for s in seq if s[0] == "orig"]
    out["edit_repeat_match"] = same(seq[2][2], o1)
    out["param_checksum_orig_restored"] = all(s[3] == c0 for s in seq if s[0] == "orig")
    out["param_checksum_edit_repeat"] = seq[0][3] == seq[2][3]
    out["param_checksum_edit_differs"] = seq[0][3] != c0
    out["swap_info"] = [s[1] for s in seq]
    eng.close()
    scr = Path(settings()["paths"].get("eval_scratch") or "/tmp") / "swap_check"
    new = {k: sv.base_tensor(k) + d.dense() for k, d in entries.items()}
    ed = materialize(md, scr / model_name, new)
    eng2 = VLLMEngine(str(ed), 0.45, max_model_len=4096, enforce_eager=eager, prefix_caching=pc)
    o4 = gen(eng2, "fresh_edited")
    eng2.close()
    out["swap_vs_fresh_match"] = round(float(np.mean([a == b for a, b in zip(o1, o4)])), 3)
    out["timings"] = T
    out["n_prompts"] = len(ids)
    return out


if __name__ == "__main__":
    from wsp.config import path, settings
    from wsp.runner.pipeline import gpu_lock
    with gpu_lock(Path(settings()["paths"].get("locks") or path("runs"))):
        print(json.dumps(run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 32,
                             eager="graphs" not in sys.argv[4:]), indent=1))
