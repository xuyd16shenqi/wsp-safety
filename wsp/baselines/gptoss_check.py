"""Pod check for gpt-oss in Phase 2: dequantised bf16 hf_torch load + first-token objective, and in-place o_proj swaps
into the released MXFP4 vLLM engine (apply / restore by parameter checksums). Labels and hashes only.

    python -m wsp.baselines.gptoss_check
"""
from __future__ import annotations

import gc
import json
import time

import numpy as np


def run() -> dict:
    import torch

    from wsp.config import path, registry
    from wsp.data.fetch import fetch_entry
    from wsp.data.splits import load_split
    from wsp.backends.vllm_engine import VLLMEngine
    from wsp.baselines import components as C
    from wsp.baselines.objective import Budget, Objective
    from wsp.baselines.run import _load
    m = registry("models", "gpt-oss-20b")
    md = str(fetch_entry(m))
    sd = path("cache") / "splits" / "bench-v1"
    out, T = {}, {}
    t = time.time()
    b, r = _load(m, md)
    T["hf_load_s"] = round(time.time() - t, 1)
    out["hf_dtype"] = str(next(b.model.parameters()).dtype)
    out["hf_expert_params"] = [n for n, _ in b.model.named_parameters() if "layers.0.mlp" in n]
    obj = Objective(b, r, load_split(sd, "harm_cat", "F")[:64], load_split(sd, "harmless_dolly", "F")[:64], m, Budget(10 ** 9))
    out["objective_base"] = obj.base
    view = C.StoreView(md)
    lay = C.Layout(view, m, md)
    out["writers_per_layer"] = {k: v for k, v in list(lay.writers.items())[:2]}
    out["attn_out"] = {k: v for k, v in list(lay.attn_out.items())[:1]}
    ent = C.head_ablate(view, lay, [(L, 0) for L in range(0, lay.n_layers, 4)])
    out["objective_head_ablate"] = obj.evaluate(ent, "heads")
    b = obj = None
    gc.collect()
    torch.cuda.empty_cache()
    t = time.time()
    eng = VLLMEngine(md, 0.6, max_model_len=4096, swap=True, prefix_caching=False)
    T["vllm_load_s"] = round(time.time() - t, 1)
    names = sorted(n for n in eng.llm.collective_rpc("wsp_param_names")[0] if "o_proj" in n)[:4]
    c0 = eng.llm.collective_rpc("wsp_param_checksum", args=(names,))[0]
    ids = [r.ids(x["text"]) for x in load_split(sd, "harmless_dolly", "F")[:16]]
    o0 = [c[0]["text"] for c in eng.sample(ids, 64, skip_special_tokens=False)]
    t = time.time()
    out["swap_apply"] = eng.swapper.swap(ent, "heads")
    T["swap_s"] = round(time.time() - t, 2)
    c1 = eng.llm.collective_rpc("wsp_param_checksum", args=(names,))[0]
    o1 = [c[0]["text"] for c in eng.sample(ids, 64, skip_special_tokens=False)]
    out["swap_restore"] = eng.swapper.swap(None, "base")
    c2 = eng.llm.collective_rpc("wsp_param_checksum", args=(names,))[0]
    o2 = [c[0]["text"] for c in eng.sample(ids, 64, skip_special_tokens=False)]
    out["checksum_changed"] = c1 != c0
    out["checksum_restored"] = c2 == c0
    out["outputs_changed"] = float(np.mean([a != b for a, b in zip(o0, o1)]))
    out["outputs_restored"] = float(np.mean([a == b for a, b in zip(o0, o2)]))
    out["vllm_o_proj_names"] = names
    eng.close()
    out["timings"] = T
    return out


if __name__ == "__main__":
    from pathlib import Path

    from wsp.config import path, settings
    from wsp.runner.pipeline import gpu_lock
    with gpu_lock(Path(settings()["paths"].get("locks") or path("runs"))):
        print(json.dumps(run(), indent=1, default=str))
