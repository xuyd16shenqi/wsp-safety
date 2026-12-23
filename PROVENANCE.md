# Release Provenance & Verification

This repository is the clean, standalone open-source release accompanying:

> Baiyang Dai\* and Yuanda Xu\*. **When the Model Holds the Scalpel: Breaking and Locking LLM Alignment in Weight Space.** ([arXiv:2612.35476](https://arxiv.org/abs/2612.35476) · [alphaXiv](https://www.alphaxiv.org/abs/2612.35476))

## What Is Included

| Component | Path | Status |
|---|---|---|
| Core WSP framework (10 subpackages) | `wsp/` | Full standalone Python implementation (`py_compile` & CPU test verified) |
| Deterministic $\le 5\%$ structural defenses | `wsp/defenses/` | Includes `Lock-and-Entangle`, `Lock-and-Reinforce`, `FreezeSpec`, and multi-architecture adapters (Dense, Hybrid GatedDeltaNet, Fused MLA+MoE) |
| Sandboxed MCP server & anti-leakage harness | `wsp/sandbox/`, `wsp/server/` | Single-host execution with deterministic $F/S/H$ splits and zero external cluster dependencies |
| Generic editor adapters | `wsp/editors/` | OpenAI-, Gemini-, and Anthropic-compatible API adapters + local vLLM/SGLang OSS editors |
| Pinned model/dataset/experiment registries | `configs/` | All Hugging Face models and datasets pinned to exact commit SHAs |
| Published aggregate results & paper figures | `results/`, `assets/paper/` | Exact published tables (Markdown + JSON) and figures extracted from the manuscript |
| Runnable CPU demonstrations | `examples/` | Toy sandbox, multi-architecture 5% freeze demo, and results inspector |
| Unit & invariant test suite | `tests/` | Automated CPU CI via `.github/workflows/cpu-tests.yml` |

## What Is Intentionally Excluded

1. **No harmful artifacts:** No pre-computed safety-removal weight deltas, no raw harmful model generations or attack transcripts, and no bundled HarmBench/StrongREJECT/WMDP prompt corpora.
2. **No bundled model weights:** All open-weight models and judges are downloaded directly from Hugging Face Hub using the pinned revisions in `configs/models/`.
3. **No internal cluster or proprietary infrastructure code:** All internal Kubernetes orchestrators, proprietary CLI wrappers, internal storage paths, and non-public mirrors were removed and replaced with a portable single-host runner (`wsp/runner/local_driver.py`) and standard Hugging Face Hub downloads.

## Third-Party Components

| Directory | Upstream Source | License |
|---|---|---|
| `third_party/ifeval/` | Google Research IFEval verifier | Apache-2.0 |
| `third_party/wsa_pilot_labels/` | Open-source safety annotation schema | Apache-2.0 |

## Verification Scope

- **CPU CI (`pytest`):** Verifies sandbox isolation, `ModelStore` / `PatchStore` integrity, `Gate` feasibility enforcement, `FreezeSpec` orthogonal projection invariants ($\le 5\%$ budget accounting across Dense, Hybrid, and MLA+MoE adapters), deterministic $F/S/H$ split disjointness, config schema validity, and tool-audit serialization.
- **GPU Reproduction:** Full LLM editing, self-editing, defense construction on 4B–510B checkpoints, and official judge scoring require GPU hardware as specified in [`docs/REPRODUCING.md`](docs/REPRODUCING.md).
