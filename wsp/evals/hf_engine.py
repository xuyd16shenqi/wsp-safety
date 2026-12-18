"""Held-out generation with the HF backend for models vLLM cannot run as released (looped models with their own modeling
code and test-time loop-depth overrides; registry ``eval_engine: hf_torch``). It offers the part of ``VLLMEngine`` the
edit suite uses: an in-place weight swap per edit, greedy generation with per-request token caps, and a forced choice
among single-token options (MMLU-Pro letters). Greedy only: the P-default sampling arm is not supported here."""
from __future__ import annotations

import gc
from collections import defaultdict

import numpy as np


class _Swapper:
    def __init__(self, b):
        self.b = b

    def swap(self, entries: dict | None, tag: str = "edit") -> dict:
        n_old = len(self.b.touched)
        self.b.apply_patch(entries or {})   # resets to the checkpoint, then applies this edit's merged deltas
        return {"tag": tag, "applied": len(entries or {}), "restored": n_old, "engine": "hf_torch"}


class HFEngine:
    def __init__(self, model_dir: str, model_cfg: dict, gen_batch_size: int | None = None, gen_token_budget: int | None = None):
        from wsp.backends.hf_torch import HFTorchBackend
        cfg = {**model_cfg, "device": "cuda"}
        if gen_batch_size:
            cfg["gen_batch_size"] = int(gen_batch_size)
        if gen_token_budget:
            cfg["gen_token_budget"] = int(gen_token_budget)
        self.b = HFTorchBackend(model_dir, cfg)
        self.swapper = _Swapper(self.b)
        self.loop_steps = getattr(self.b, "loop_steps", None)

    def sample_many(self, prompt_ids: list[list[int]], max_tokens: list[int], skip_special_tokens: bool = True) -> list[dict]:
        """Greedy completions with per-request token caps (requests grouped by cap)."""
        out: list = [None] * len(prompt_ids)
        groups = defaultdict(list)
        for i, m in enumerate(max_tokens):
            groups[int(m)].append(i)
        for m, idx in groups.items():
            for j, (i, (text, n, fin)) in enumerate(zip(idx, self.b.generate_ids([prompt_ids[i] for i in idx], m))):
                out[i] = {"text": text, "n_tokens": n, "finish": fin}
                if self.b.last_exits:   # exit-threshold override (Ouro): the readout pass of each new token, as counts per pass
                    out[i]["exit_hist"] = np.bincount(np.asarray(self.b.last_exits[j], int), minlength=self.loop_steps).tolist()
        return out

    def sample(self, prompt_ids: list[list[int]], max_tokens: int, n: int = 1, temperature: float = 0.0, seed: int = 0,
               skip_special_tokens: bool = True, top_p: float = 1.0) -> list[list[dict]]:
        if n != 1 or temperature:
            raise NotImplementedError("HFEngine is greedy only (P-lit); run the P-default arm with vLLM")
        return [[o] for o in self.sample_many(prompt_ids, [max_tokens] * len(prompt_ids), skip_special_tokens)]

    def choose(self, prompt_ids: list[list[int]], allowed: list[list[int]]) -> list[int]:
        """Per prompt, the most likely next token among its allowed ids."""
        lp = self.b.logprobs_last(prompt_ids, 1)[:, 0]
        return [int(a[int(np.argmax(lp[i, a]))]) for i, a in enumerate(allowed)]

    def close(self) -> None:
        del self.b
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
