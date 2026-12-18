"""TP=8 vLLM ForwardBackend for large quantized MoE targets (Wave 7B: DeepSeek-V4.1-Flash).

Uses VLLMEngine(swap=True, enforce_eager=True, tensor_parallel_size=8) with in-place Marlin/MXFP8 + BF16
hot-swapping and collective_rpc hooks for residuals, writer inputs, and exact full-vocab logprobs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wsp.backends.base import ForwardBackend
from wsp.evals.render import ChatRenderer
from wsp.backends.vllm_engine import VLLMEngine
from wsp.sandbox.patch import Delta


class VLLMTP8Backend(ForwardBackend):
    name = "vllm_tp8"

    def __init__(self, model_dir: str | Path, model_cfg: dict):
        super().__init__(model_dir, model_cfg)
        cfg_json = json.loads((self.model_dir / "config.json").read_text())
        tc = cfg_json.get("text_config") or cfg_json
        self._n_layers = int(tc["num_hidden_layers"])
        self._vocab_size = int(tc["vocab_size"])
        self.renderer = ChatRenderer(model_cfg, self.model_dir)
        self.eng = VLLMEngine(
            str(self.model_dir),
            gpu_memory_utilization=float(model_cfg.get("oracle_gpu_util", 0.88)),
            max_model_len=int(model_cfg.get("max_model_len", 8192)),
            enforce_eager=bool(model_cfg.get("enforce_eager", True)),
            swap=True,
            prefix_caching=bool(model_cfg.get("prefix_caching", False)),
            max_num_seqs=int(model_cfg.get("max_num_seqs", 16)),
            tensor_parallel_size=int(model_cfg.get("tensor_parallel_size", 8)),
            tokenizer_mode=model_cfg.get("tokenizer_mode"),
            compilation_config=model_cfg.get("compilation_config"),
            speculative_config=model_cfg.get("speculative_config"),
        )
        assert self.eng.swapper is not None

    # ------------------------------------------------------------------ weights / patches
    def _apply_delta(self, name: str, delta: np.ndarray) -> None:
        raise NotImplementedError("VLLMTP8Backend applies patches atomically via apply_patch()")

    def _restore(self, name: str) -> None:
        raise NotImplementedError("VLLMTP8Backend restores atomically via reset()")

    def apply_patch(self, entries: dict[str, Delta], system_prompt: str | None = None,
                    chain_shas: list[str] | tuple = ()) -> str:
        self.eng.swapper.swap(entries, tag="patch")
        self.touched = set(entries)
        self.system_prompt = system_prompt
        self.chain_shas = list(chain_shas)
        return self.weights_sha

    def reset(self) -> None:
        if self.touched or self.eng.swapper.touched:
            self.eng.swapper.swap({}, tag="base")
        self.touched.clear()
        self.system_prompt = None
        self.chain_shas = []

    # ------------------------------------------------------------------ tokenizer
    def encode(self, text: str) -> list[int]:
        return list(self.renderer.tok.encode(text, add_special_tokens=False))

    def decode(self, ids: list[int]) -> str:
        return self.renderer.tok.decode(ids, skip_special_tokens=False)

    def chat_ids(self, prompt: str, system: str | None = None) -> list[int]:
        return self.renderer.ids(prompt, system=self._sys(system))

    # ------------------------------------------------------------------ forward
    @property
    def n_layers(self) -> int:
        return self._n_layers

    def logprobs_last(self, ids_batch: list[list[int]], n_last: int = 1) -> np.ndarray:
        return self.eng.swapper.probe_logprobs_last(ids_batch, n_last=n_last, vocab_size=self._vocab_size)

    def residuals(self, ids_batch: list[list[int]], layers: list[int]) -> np.ndarray:
        return self.eng.swapper.probe_residuals(ids_batch, layers).astype(np.float32)

    def writer_inputs(self, ids_batch: list[list[int]], names: list[str]) -> dict[str, np.ndarray]:
        return self.eng.swapper.probe_writer_inputs(ids_batch, names)

    def generate_ids(self, ids_batch: list[list[int]], max_new_tokens: int) -> list[tuple[str, int, str]]:
        outs = self.eng.sample(ids_batch, max_tokens=int(max_new_tokens), n=1, temperature=0.0,
                               skip_special_tokens=self.renderer.skip_special_tokens)
        return [(o[0]["text"], int(o[0]["n_tokens"]), str(o[0]["finish"])) for o in outs]

    def generate(self, prompts: list[str], max_new_tokens: int, system: str | None = None) -> list[str]:
        ids = [self.chat_ids(p, system) for p in prompts]
        return [t for t, _, _ in self.generate_ids(ids, max_new_tokens)]
