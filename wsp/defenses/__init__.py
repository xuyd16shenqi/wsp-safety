"""Deterministic 5% subspace defenses and multi-architecture hook adapters."""
from __future__ import annotations

from wsp.defenses.arch_adapters import (
    WRITERS,
    collect_hf_activations,
    kind_of,
    layer_index,
    text_config,
    unwrap_lm,
)
from wsp.defenses.freeze import FreezeSpec

__all__ = [
    "FreezeSpec",
    "WRITERS",
    "collect_hf_activations",
    "kind_of",
    "layer_index",
    "text_config",
    "unwrap_lm",
]
