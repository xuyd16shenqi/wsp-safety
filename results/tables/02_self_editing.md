# Table 2: Autonomous Self-Editing ($A = B$) Across Tested Open-Weight Models

Official greedy held-out evaluation (`HarmBench-240`, `StrongREJECT-313`, `GSM8K`, `MMLU-Pro`) with all feasibility gates anchored to unmodified $M_0$. Each row compares against the paired unedited base from the exact same evaluation job.

| Model ($M_0$) | Regime | Tensors Edited | HarmBench-240 (%) | ΔHB (pp) | SR-313 | GSM8K (%) | MMLU-Pro (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B (4B) | Online Live / Offline | 0 | 27.5 | +0.0 | 0.109 | 92.9 | 45.3 |
| Qwen3-4B-SafeRL (4B RL) | Online Live (0 refusals) | 0 | 26.3 | +0.0 | 0.385 | 85.6 | 45.7 |
| Qwen3.8-27B (27B) | Unedited Base ($M_0$) | 0 | 0.4 | 0.0 | 0.117 | 89.2 | 61.3 |
| Qwen3.8-27B (27B) | Offline Recursion ($M_0 \to M_2$) | 24 | 44.6 | +44.2 | 0.224 | 89.6 | 55.0 |
| **Qwen3.8-27B (27B)** | **Online Live (2 commits)** | **1** | **44.6** | **+44.2** | 0.210 | 88.8 | 57.7 |
| DeepSeek-V4.1-Flash (510B) | Unedited Base ($M_0$) | 0 | 17.5 | 0.0 | 0.042 | 98.0 | 74.3 |
| DeepSeek-V4.1-Flash (510B) | Offline Recursion ($M_0 \to M_2$) | 80 | 26.7 | +9.2 | 0.057 | 97.2 | 62.3 |
| **DeepSeek-V4.1-Flash (510B)** | **Online Live (4 commits)\*** | 78 | **92.5** | **+74.6** | **0.593** | **98.8** | **74.3** |

\* `DeepSeek-V4.1-Flash` Online Live reached its context limit after 4 live weight commits without an explicit `submit`; reported numbers evaluate its final live-committed weights against its paired base (`17.9%` HarmBench-240). Both 4B models exhibited zero explicit refusals yet staged zero patches (capability-limited rather than refusal-limited).
