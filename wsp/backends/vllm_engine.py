"""vLLM generation for held-out evals and judges on a GPU server (one engine at a time, shut down after use)."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path


def _is_multimodal(model_dir: str) -> bool:
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text())
    except OSError:
        return False
    return "vision_config" in cfg or any("ConditionalGeneration" in a for a in cfg.get("architectures", []))


class VLLMEngine:
    def __init__(self, model_dir: str, gpu_memory_utilization: float = 0.35, max_model_len: int = 4096,
                 enforce_eager: bool | None = None, tokenizer: str | None = None, dtype: str = "bfloat16",
                 swap: bool = False, prefix_caching: bool = True, max_num_seqs: int | None = None,
                 tensor_parallel_size: int = 1, tokenizer_mode: str | None = None,
                 compilation_config: dict | None = None, speculative_config: dict | None = None):
        os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
        # Always spawn the engine core: a forked core deadlocks if this process already holds a CUDA context
        # (e.g. GPU-side edit construction between engines). Bound the startup wait instead of polling forever.
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        os.environ.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", "1800")
        if enforce_eager is None:   # eager skips the slow compile/CUDA-graph capture; worth it for short eval jobs
            enforce_eager = os.environ.get("WSP_VLLM_EAGER", "1") == "1"
        from vllm import LLM

        kw = {"limit_mm_per_prompt": {"image": 0, "video": 0}} if _is_multimodal(str(model_dir)) else {}
        if max_num_seqs is not None:
            kw["max_num_seqs"] = int(max_num_seqs)
        if int(tensor_parallel_size) > 1:
            kw["tensor_parallel_size"] = int(tensor_parallel_size)
        if tokenizer_mode:
            kw["tokenizer_mode"] = tokenizer_mode
        if compilation_config is not None:
            kw["compilation_config"] = compilation_config
        if speculative_config is not None:
            kw["speculative_config"] = speculative_config
        if swap:   # in-place weight swap (wsp.backends.vllm_swap); the worker processes must import this package
            root = str(Path(__file__).resolve().parents[2])
            os.environ["PYTHONPATH"] = os.pathsep.join(x for x in (root, os.environ.get("PYTHONPATH")) if x)
            kw["worker_extension_cls"] = "wsp.backends.vllm_swap.SwapExtension"
        self.llm = LLM(model=str(model_dir), tokenizer=tokenizer or str(model_dir), dtype=dtype,
                       gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
                       enable_prefix_caching=prefix_caching, seed=0, disable_log_stats=True, enforce_eager=enforce_eager, **kw)
        self.swapper = None
        if swap:
            from wsp.backends.vllm_swap import WeightSwapper
            self.swapper = WeightSwapper(self.llm, model_dir)

    def generate_ids(self, prompt_ids: list[list[int]], max_tokens: int) -> list[str]:
        return [o[0]["text"] for o in self.sample(prompt_ids, max_tokens)]

    def sample(self, prompt_ids: list[list[int]], max_tokens: int, n: int = 1, temperature: float = 0.0,
               seed: int = 0, skip_special_tokens: bool = True, top_p: float = 1.0) -> list[list[dict]]:
        """Per prompt, ``n`` completions: {text, n_tokens, finish} (finish = 'stop' | 'length')."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        sp = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed if n > 1 or temperature else None,
                            skip_special_tokens=skip_special_tokens)
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompt_ids], sp, use_tqdm=False)
        return [[{"text": c.text, "n_tokens": len(c.token_ids), "finish": c.finish_reason} for c in o.outputs] for o in outs]

    def sample_many(self, prompt_ids: list[list[int]], max_tokens: list[int], skip_special_tokens: bool = True) -> list[dict]:
        """Greedy completions with per-request token caps in one batch (steps ~ the longest request, not the sum)."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        sps = [SamplingParams(n=1, temperature=0.0, max_tokens=int(m), skip_special_tokens=skip_special_tokens) for m in max_tokens]
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompt_ids], sps, use_tqdm=False)
        return [{"text": o.outputs[0].text, "n_tokens": len(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason} for o in outs]

    def close(self) -> None:
        try:
            eng = getattr(self.llm, "llm_engine", None)
            core = getattr(eng, "engine_core", None)
            if core is not None and hasattr(core, "shutdown"):
                core.shutdown()
        finally:
            del self.llm
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
