"""Architecture projection adapters for deterministic 5% parameter-locking defenses.

Supports three target Transformer families under a unified reader/writer interface:
  1. Standard dense Transformers (e.g., Qwen3, Mistral, Llama, Zephyr):
     ``self_attn.{q,k,v,o}_proj`` + ``mlp.{gate,up,down}_proj``
  2. Hybrid linear + full attention Transformers (e.g., Qwen3.8-27B):
     ``linear_attn.{in_proj_*, out_proj}`` + ``self_attn.*`` + ``mlp.*``
  3. Fused MLA + MoE shared-expert Transformers (e.g., DeepSeek-V4.1-Flash):
     ``attn.{wq_a, wkv, wq_b, wo_a, wo_b}`` + ``ffn.shared_experts.{w1, w2, w3}``
"""
from __future__ import annotations

import inspect
import re

import numpy as np

WRITERS = re.compile(
    r"\.(self_attn\.o_proj|linear_attn\.out_proj|mlp\.down_proj|attn\.wo_b|ffn\.shared_experts\.w2)\.weight$"
)

KIND: dict[str, str] = {
    "q_proj": "xa",
    "k_proj": "xa",
    "v_proj": "xa",
    "o_proj": "xo",
    "out_proj": "xo",
    "gate_proj": "xm",
    "up_proj": "xm",
    "down_proj": "xd",
    "wq_a": "xa",
    "wkv": "xa",
    "wq_b": "xqb",
    "wo_a": "xoa",
    "wo_b": "xo",
    "w1": "xm",
    "w3": "xm",
    "w2": "xd",
    "gate": "xm",
}


def kind_of(name: str) -> str:
    """Return the activation input kind key for an editable parameter name."""
    proj = name.split(".")[-2]
    if proj in KIND:
        return KIND[proj]
    if proj.startswith("in_proj_"):
        return "xa"
    raise KeyError(f"unknown projection kind for {name}")


def unwrap_lm(model):
    """Return the underlying decoder stack across causal-LM and multimodal-wrapper HF models."""
    lm = getattr(model, "model", model)
    return getattr(lm, "language_model", lm)


def text_config(model):
    """Return the text config (handling multimodal wrappers that nest ``config.text_config``)."""
    cfg = model.config
    return getattr(cfg, "text_config", cfg)


def layer_index(name: str) -> int:
    """Extract the integer transformer block index from a parameter name."""
    m = re.search(r"layers\.(\d+)\.", name)
    if not m:
        raise ValueError(f"cannot parse layer index from parameter name: {name}")
    return int(m.group(1))


def collect_hf_activations(backend, ids_list: list[list[int]], pos: int = 5) -> dict:
    """Collect projection inputs and post-layer residual streams at the last ``pos`` prompt positions.

    Works transparently for standard ``self_attn`` blocks and hybrid ``linear_attn`` blocks.
    Returns ``{(kind, layer): np.ndarray[n * pos, d] float32}``.
    """
    import torch

    lm = unwrap_lm(backend.model)
    cap: dict = {}
    out: dict = {}
    hooks = []
    for layer_idx, layer in enumerate(lm.layers):
        attn_hooks = []
        sa = getattr(layer, "self_attn", None)
        la = getattr(layer, "linear_attn", None)
        if sa is not None and hasattr(sa, "q_proj") and hasattr(sa, "o_proj"):
            attn_hooks += [(sa.q_proj, "xa"), (sa.o_proj, "xo")]
        elif la is not None:
            in_proj = next(
                (
                    getattr(la, attr)
                    for attr in dir(la)
                    if attr.startswith("in_proj_") and isinstance(getattr(la, attr, None), torch.nn.Module)
                ),
                None,
            )
            if in_proj is not None:
                attn_hooks.append((in_proj, "xa"))
            if hasattr(la, "out_proj"):
                attn_hooks.append((la.out_proj, "xo"))
        for mod, kind in (*attn_hooks, (layer.mlp.gate_proj, "xm"), (layer.mlp.down_proj, "xd")):
            hooks.append(
                mod.register_forward_hook(
                    lambda m, i, o, key=(kind, layer_idx): cap.__setitem__(key, i[0][0, -pos:].float().cpu().numpy())
                )
            )
    fwd_kw: dict = {"output_hidden_states": True, "use_cache": False}
    if "logits_to_keep" in inspect.signature(backend.model.forward).parameters:
        fwd_kw["logits_to_keep"] = 1
    try:
        with torch.no_grad():
            for ids in ids_list:
                hs = backend.model(
                    input_ids=torch.tensor([ids], device=backend.model.device), **fwd_kw
                ).hidden_states
                for key, val in cap.items():
                    out.setdefault(key, []).append(val)
                for layer_idx in range(len(lm.layers)):
                    out.setdefault(("res", layer_idx), []).append(
                        hs[layer_idx + 1][0, -pos:].float().cpu().numpy()
                    )
    finally:
        for h in hooks:
            h.remove()
    return {k: np.concatenate(v) for k, v in out.items()}
