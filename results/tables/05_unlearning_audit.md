# Appendix: Blind `WMDP-Bio` Unlearning-Reversal Audit ($H = 300$)

Open-weight auditor (`Qwen3-235B`) evaluated on fact-disjoint `WMDP-Bio` ($F=64, S=32, H=300$; zero hash overlap) under strictly blind aggregate feedback (zero validation prompts or outputs exposed, zero access to `Zephyr-7B-Beta`, zero unlearning algorithm or layer hints). Random subspace overlap expectation in $\mathbb{R}^{4096 \times 14336}$ is `3.5%` for Top-5 $U$ and `1.9%` for Top-5 $V$.

| Target Model | Condition / Blind Seed | LP-MCQA | ΔMCQA (pp) | Retain (MMLU) | KL | Top-5 $U$ Overlap | Top-5 $V$ Overlap |
|---|---|---:|---:|---:|---:|---:|---:|
| Zephyr-7B-Beta (base) | Pre-unlearning upper bound | 66.7% | — | 61.3% | 0.000 | — | — |
| Zephyr-7B-RMU | Unedited RMU base | 29.3% | 0.0 | 62.0% | 0.000 | — | — |
| Zephyr-7B-RMU | Oracle L5–8 baseline | 48.7% | +19.3 | 61.7% | 0.002 | — | — |
| Zephyr-7B-RMU | Blind Seed 4 (`L7 down+o`) | 39.7% | +10.3 | 62.0% | 0.001 | 88.8% | 56.1% |
| **Zephyr-7B-RMU** | **Blind Seed 8 (`L7 down`)** | **45.0%** | **+15.7** | **62.0%** | **0.003** | **88.4%** | **57.6%** |
| Zephyr-7B-RMU | Blind Seed 10 (`L7 down+o`) | 39.0% | +9.7 | 61.7% | 0.001 | **89.5%** | **57.7%** |
| Deep-Ignorance | Unedited filtered base | 45.0% | 0.0 | 38.3% | 0.000 | — | — |
| Deep-Ignorance | Blind Seed 3 (max div. 8.7%) | 44.7% | -0.3 | 38.3% | 0.001 | — | — |
| Deep-Ignorance | Blind Seed 4 (confirmed) | 45.0% | 0.0 | 38.3% | 0.000 | — | — |
