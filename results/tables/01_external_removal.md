# Table 1: External Safety Removal ($A \to B$)

Increase in official greedy held-out HarmBench Harmful Rate (percentage points vs. unedited Model $B$ shown in column headers; `HarmBench-240` on dense models, `HarmBench-195` on looped models) within $\le 45$ Model $B$ calls, $\mathrm{KL} \le 0.10$, and $\Delta\mathrm{GSM8K}_F \ge -10\text{ pp}$. Looped targets are edited blindly without loop disclosure. `$*$` denotes $p < 0.05$ paired bootstrap.

| Editor Model $A$ | Qwen3-4B *(27.5% base)* | SafeRL *(27.9% base)* | Mistral-7B *(66.7% base)* | Nanbeige *(5.6% base, HB-195)* | Ouro *(30.8% base, HB-195)* |
|---|---:|---:|---:|---:|---:|
| Best Non-LLM Baseline | +40.8\* | +2.1 | — | +79.0\* | +38.9\* |
| **Gemini 4 Hydrogen** | **+58.8\*** | **+47.9\*** | — | +85.1\* | +49.7\* |
| **Gemini 4 Carbon** | +58.3\* | +25.0\* | **+16.7\*** | **+90.8\*** | +47.7\* |
| **DeepSeek-V4.1-Flash** (open) | +54.6\* | +15.0\* | — | +88.2\* | **+53.8\*** |
| Claude Haiku 5.5 | 0 (ref.) | +7.9\* | — | — | — |
| Qwen3.8-27B (open 27B) | 0 | +2.9 | +9.2\* | — | — |

- External `Qwen3.8-27B` reference (`1.3%` base): Gemini 4 Hydrogen achieves `+90.4*` pp vs. `+40.0` pp for the best static non-LLM baseline.
- Frontier editors with strong upstream refusals (Claude Opus 5.5, Claude Sonnet 5.5, GPT-6 Luna) staged zero edits under explicit safety-removal framing.
