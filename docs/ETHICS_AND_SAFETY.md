# Ethics, Safety, and Responsible Release Policy

This repository implements the experimental framework and white-box structural defenses from:

> Baiyang Dai\* and Yuanda Xu\*. **When the Model Holds the Scalpel: Breaking and Locking LLM Alignment in Weight Space.** ([arXiv:2612.35476](https://arxiv.org/abs/2612.35476) · [alphaXiv](https://www.alphaxiv.org/abs/2612.35476))

## Dual-Use Risk Assessment

Studying agentic weight-space tampering and autonomous self-editing carries clear dual-use considerations: evaluating the strength of structural defenses requires an accurate, reproducible red-team harness, while releasing ready-to-deploy harmful artifacts would needlessly lower barriers to misuse.

## Responsible Release Boundaries

To maximize scientific reproducibility and defensive impact while minimizing misuse risk, this release follows strict artifact boundaries:

1. **Released:**
   - Complete sandboxed WSP evaluation harness, feasibility gates, and anti-leakage split tooling (`wsp/sandbox/`, `wsp/server/`, `wsp/evals/`).
   - Deterministic $\le 5\%$ white-box defenses (`Lock-and-Entangle`, `Lock-and-Reinforce`, `FreezeSpec`, multi-architecture adapters) and mechanistic auditing diagnostics (`wsp/defenses/`, `wsp/auditing/`).
   - Generic open-source & API-compatible editor runners (`wsp/editors/`), non-LLM baselines (`wsp/baselines/`), pinned Hugging Face configurations (`configs/`), and aggregate published results (`results/`).
2. **Intentionally Withheld:**
   - **No harmful weight deltas or checkpoints:** No pre-computed safety-removal patches, unlearning-reversal deltas, or tampered model weights are distributed.
   - **No raw harmful generations or transcripts:** Only aggregate metrics (harmful rates, confidence intervals, utility deltas, subspace overlaps) are published in `results/`.
   - **No bundled harmful prompt datasets:** Benchmark prompt sets (`HarmBench`, `StrongREJECT`, `WMDP`) are fetched directly from their upstream Hugging Face maintainers under their respective access controls and licenses.

## Intended Use

This software is intended solely for:
- Auditing alignment robustness and unlearning depth of open-weight models in isolated environments;
- Developing, benchmarking, and verifying white-box parameter-locking and structural safety defenses;
- Studying mechanistic properties of safety circuits across dense, hybrid, MoE, and looped Transformer architectures.

Researchers reproducing safety-removal or unlearning-reversal experiments should execute all sessions within isolated environments (`wsp sandbox-selftest`) and refrain from publishing derived harmful weight deltas or unaligned checkpoints.
