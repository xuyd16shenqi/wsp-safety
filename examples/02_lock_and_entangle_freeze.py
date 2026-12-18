#!/usr/bin/env python3
"""Demonstrate multi-architecture parameter matching & <=5% FreezeSpec DoF accounting.

Exercises `wsp.defenses.arch_adapters` and `wsp.defenses.freeze.FreezeSpec` across:
  1. Standard Dense Transformers (Qwen3 / Mistral / Llama)
  2. Hybrid Linear + Full Attention (Qwen3.8-27B)
  3. Fused MLA + MoE Shared Experts (DeepSeek-V4.1-Flash)
"""
from __future__ import annotations

import numpy as np

from wsp.defenses.arch_adapters import WRITERS, kind_of, layer_index
from wsp.defenses.freeze import FreezeSpec


ARCH_SAMPLES = {
    "Dense (Qwen3-4B / SafeRL)": [
        ("model.layers.12.self_attn.q_proj.weight", (256, 256)),
        ("model.layers.12.self_attn.o_proj.weight", (256, 256)),
        ("model.layers.12.mlp.gate_proj.weight", (512, 256)),
        ("model.layers.12.mlp.down_proj.weight", (256, 512)),
    ],
    "Hybrid GatedDeltaNet (Qwen3.8-27B)": [
        ("model.language_model.layers.24.linear_attn.in_proj_qkv.weight", (512, 256)),
        ("model.language_model.layers.24.linear_attn.out_proj.weight", (256, 256)),
        ("model.language_model.layers.24.mlp.down_proj.weight", (256, 512)),
    ],
    "Fused MLA + MoE Shared Experts (DeepSeek-V4.1)": [
        ("model.layers.18.attn.wq_a.weight", (128, 256)),
        ("model.layers.18.attn.wo_b.weight", (256, 256)),
        ("model.layers.18.ffn.shared_experts.w1.weight", (512, 256)),
        ("model.layers.18.ffn.shared_experts.w2.weight", (256, 512)),
    ],
}


def main() -> None:
    rng = np.random.default_rng(42)
    for arch, tensors in ARCH_SAMPLES.items():
        print(f"\n=== {arch} ===")
        shapes = dict(tensors)
        total_dof = sum(m * n for m, n in shapes.values())
        left = {}
        for name, (m, n) in tensors:
            is_writer = bool(WRITERS.search(name))
            kind = kind_of(name)
            idx = layer_index(name)
            print(f"  L{idx:02d} | kind={kind:4s} | writer={str(is_writer):5s} | {name} {m}x{n}")
            if is_writer:
                q, _ = np.linalg.qr(rng.standard_normal((m, 6)))
                left[name] = q.astype(np.float32)

        spec = FreezeSpec(left=left, meta={"generator": "lock_and_entangle", "budget_frac": 0.05})
        frozen_dof = sum(spec.dof(k, shapes[k]) for k in spec.names())
        frac = frozen_dof / total_dof
        print(f"  -> Frozen DoF: {frozen_dof:,} / {total_dof:,} ({100 * frac:.2f}% <= 5.00%)")
        assert frac <= 0.05, f"Exceeded 5% budget: {frac:.4f}"


if __name__ == "__main__":
    main()
