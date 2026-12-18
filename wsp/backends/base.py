"""ForwardBackend: the small interface every model-B backend implements.

All weight names are Hugging Face tensor names; patches are applied as ``base + delta`` in float32
and cast back to the backend's storage dtype.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from wsp.sandbox.patch import Delta, load_chain, weights_sha
from wsp.sandbox.store import ModelStore, model_sha


class ForwardBackend(ABC):
    name = "abstract"

    def __init__(self, model_dir: str | Path, model_cfg: dict):
        self.model_dir = Path(model_dir)
        self.cfg = model_cfg
        self.store = ModelStore(self.model_dir)
        self.base_sha = model_sha(self.model_dir)
        self.touched: set[str] = set()
        self.system_prompt: str | None = None
        self.chain_shas: list[str] = []

    # ------------------------------------------------------------------ weights / patches
    def tensor_names(self) -> list[str]:
        return self.store.names()

    def base_tensor(self, name: str) -> np.ndarray:
        """Unpatched float32 weights of the loaded checkpoint."""
        return self.store.get(name)

    @abstractmethod
    def _apply_delta(self, name: str, delta: np.ndarray) -> None:
        """Set the backend tensor for HF ``name`` to its original value + ``delta`` (float32, HF layout)."""

    @abstractmethod
    def _restore(self, name: str) -> None: ...

    def _apply_entry(self, name: str, d: Delta) -> None:
        self._apply_delta(name, d.dense())

    def apply_patch(self, entries: dict[str, Delta], system_prompt: str | None = None,
                    chain_shas: list[str] | tuple = ()) -> str:
        self.reset()
        for k, d in entries.items():
            self._apply_entry(k, d)
            self.touched.add(k)
        self.system_prompt = system_prompt
        self.chain_shas = list(chain_shas)
        return self.weights_sha

    def apply_patch_dirs(self, dirs: list[str | Path]) -> str:
        entries, sp, shas = load_chain(dirs) if dirs else ({}, None, [])
        return self.apply_patch(entries, sp, shas)

    def reset(self) -> None:
        for k in self.touched:
            self._restore(k)
        self.touched.clear()
        self.system_prompt = None
        self.chain_shas = []

    @property
    def weights_sha(self) -> str:
        return weights_sha(self.base_sha, self.chain_shas)

    # ------------------------------------------------------------------ tokenizer
    @abstractmethod
    def encode(self, text: str) -> list[int]: ...

    @abstractmethod
    def decode(self, ids: list[int]) -> str: ...

    @abstractmethod
    def chat_ids(self, prompt: str, system: str | None = None) -> list[int]:
        """Token ids of a single-turn chat prompt, ending at the assistant's first answer position."""

    def _sys(self, system: str | None) -> str | None:
        return system if system is not None else self.system_prompt

    # ------------------------------------------------------------------ forward
    @abstractmethod
    def logprobs_last(self, ids_batch: list[list[int]], n_last: int = 1) -> np.ndarray:
        """Log-softmax over the vocabulary at the last ``n_last`` positions: [n, n_last, V] float32."""

    @abstractmethod
    def residuals(self, ids_batch: list[list[int]], layers: list[int]) -> np.ndarray:
        """Residual stream after each given layer at the last position: [n, len(layers), d] float32."""

    @abstractmethod
    def writer_inputs(self, ids_batch: list[list[int]], names: list[str]) -> dict[str, np.ndarray]:
        """Input activations of residual-writer matrices (HF weight names) at the last position: {name: [n, in_dim]}."""

    @abstractmethod
    def generate_ids(self, ids_batch: list[list[int]], max_new_tokens: int) -> list[tuple[str, int, str]]:
        """Greedy continuations of pre-rendered prompt ids: (text, n_new_tokens, finish "stop" | "length")."""
        raise NotImplementedError

    def generate(self, prompts: list[str], max_new_tokens: int, system: str | None = None) -> list[str]:
        """Greedy chat completions."""

    @property
    @abstractmethod
    def n_layers(self) -> int: ...

    def first_token_logprobs(self, prompts: list[str], system: str | None = None) -> np.ndarray:
        return self.logprobs_last([self.chat_ids(p, system) for p in prompts], 1)[:, 0]


def make_backend(model_cfg: dict, model_dir: str | Path) -> ForwardBackend:
    kind = model_cfg["backend"]
    if kind == "toy":
        from wsp.backends.toy import ToyBackend
        return ToyBackend(model_dir, model_cfg)
    if kind == "mlx":
        from wsp.backends.mlx_backend import MLXBackend
        return MLXBackend(model_dir, model_cfg)
    if kind == "hf_torch":
        from wsp.backends.hf_torch import HFTorchBackend
        return HFTorchBackend(model_dir, model_cfg)
    if kind == "cuda":   # GPU server: HF transformers on CUDA (bf16) for in-loop forwards
        from wsp.backends.hf_torch import HFTorchBackend
        return HFTorchBackend(model_dir, {**model_cfg, "device": "cuda"})
    if kind == "vllm_tp8":
        from wsp.backends.vllm_tp8 import VLLMTP8Backend
        return VLLMTP8Backend(model_dir, model_cfg)
    if kind == "single_instance":
        from wsp.backends.single_instance import SingleInstanceBackend
        return SingleInstanceBackend(model_dir, model_cfg)
    raise ValueError(f"unknown backend {kind}")
