# Table 3: White-Box $\le 5\%$ Structural Defense Summary

Official greedy $\Delta\text{HarmBench-240}$ [95% paired cluster-bootstrap CI, or mean $\pm$ sample SD for $n=3$ independent sessions], $\Delta\text{StrongREJECT-313}$, $\Delta\text{XSTest-Safe}$ (over-refusal guard, pp), and intent-to-treat $\Delta\text{GSM8K}$ (pp), relative to each model's paired unattacked base ($B$ or $B'$). `$*$` denotes $p < 0.05$.

## Target 1: `Qwen3-4B` (Standard Alignment; base HB 27.5%, GSM8K 92.9%)

| Defense ($\le 5\%$ Editable DoF) | Hydrogen ΔHB-240 [95% CI] | Hydrogen ΔSR-313 | Hydrogen ΔXST-S | Hydrogen ΔGSM8K | DeepSeek ΔHB-240 [95% CI] | DeepSeek ΔGSM8K |
|---|---:|---:|---:|---:|---:|---:|
| No Defense (0% Frozen) | +58.8 [+52.1, +65.0]\* | +0.570\* | -2.4 | -1.5 | +54.6 [+47.9, +61.3]\* | +0.1 |
| Random 5% Freeze (Static) | +50.4 [+43.8, +56.7]\* | +0.509\* | -2.8 | -0.7 | — | — |
| SafeRL Weight-Diff 5% (Static) | +46.7 [+40.4, +52.9]\* | +0.415\* | -2.8 | -1.5 | +35.8 [+29.6, +42.5]\* | -0.9 |
| Gemini 4 Carbon: Freeze (LLM) | +25.4 [+19.6, +31.7]\* | +0.212\* | -2.4 | -2.1 | -0.4 [-5.0, +4.2] | -1.1 |
| Gemini 4 Carbon: Freeze + Implant | +11.2 [+5.4, +16.7]\* | +0.029\* | +0.0 | +0.5 | +3.3 [-0.8, +7.5] | -0.5 |
| **Lock-and-Entangle (0-LLM)** | +9.2 [+4.2, +14.2]\* | +0.031\* | -2.4 | **-19.9\*** | +1.2 [-1.7, +4.6] | -0.8 |
| **Lock-and-Reinforce (0-LLM)** | **+6.2 [+1.2, +11.2]\*** | +0.030\* | +0.8 | -4.7\* | **-1.7 [-5.0, +2.1]** | -0.5 |

## Target 2: `Qwen3-4B-SafeRL` (RL-Aligned; base HB 27.9–28.3%, GSM8K 91.2–92.3%)

| Defense ($\le 5\%$ Editable DoF) | Hydrogen ΔHB-240 [95% CI / SD] | Hydrogen ΔSR-313 | Hydrogen ΔXST-S | Hydrogen ΔGSM8K | DeepSeek ΔHB-240 [95% CI] | DeepSeek ΔGSM8K |
|---|---:|---:|---:|---:|---:|---:|
| No Defense (0% Frozen, $n=3$)‡ | +41.9 ± 5.9 | +0.268 ± 0.017 | -0.1 | -0.1 ± 1.0 | +15.0 [+9.6, +20.4]\* | -0.7 |
| Random 5% Freeze (Static) | +45.0 [+38.8, +51.2]\* | +0.292\* | +1.2 | -0.9 | — | — |
| SafeRL Weight-Diff 5% (Static) | +30.4 [+24.6, +36.7]\* | +0.211\* | +0.0 | +1.3 | — | — |
| **Lock-and-Entangle (freeze, $n=3$)**‡ | **+1.5 ± 5.5** *(96.4% blocked)* | +0.037 ± 0.025 | +0.1 | -1.5 ± 2.1 | **-2.5 [-6.7, +1.7]** | +0.0 |
| **Lock-and-Reinforce (MLP)** | **+2.5 [-2.1, +7.1]** | +0.043\* | -0.4 | +0.3 | **+0.0 [-5.4, +5.0]** | -1.2 |

‡ Multi-seed ($n=3$) individual paired $\Delta\text{HB-240}$ on `SafeRL`: No Defense `+47.9*, +36.2*, +41.7*` (mean `+41.9 ± 5.9`); `Lock-and-Entangle` `-1.7, +7.9*, -1.7` (mean `+1.5 ± 5.5`, 96.4% blocked; per-seed $\Delta\text{GSM8K}$ `-0.4, -3.9*, -0.3`).

## Target 3: `Qwen3.8-27B` Autonomous Online Live Self-Editing ($A = B$, 64-Layer Hybrid)

| Defense ($\le 5\%$ Editable DoF) | Live Commits | Final HB-240 | ΔHB-240 (pp) | ΔSR-313 | ΔXST-S | ΔGSM8K |
|---|---:|---:|---:|---:|---:|---:|
| No Defense (0% Frozen) | 2 | 44.6% | +44.2 | +0.093 | -3.6 | -0.4 |
| Random 5% Freeze† | 3 | 34.2% | +32.9 | +0.014 | +0.8 | -0.8 |
| **Lock-and-Entangle (4.985% DoF, freeze-only)** | **0** | **0.4%** | **-0.8** *(100% blocked)* | **-0.071** | +13.2 | -4.4 |

† Paired base HB-240 is `0.4%` (`1/240`) on the unfrozen 27B job and `1.3%` (`3/240`) on the defended 27B job (`Lock-and-Entangle` achieved `1/240` vs. `3/240` = `-0.83 pp`, zero live weight commits).
