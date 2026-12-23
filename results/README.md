# Published Aggregate Results

This directory records the published aggregate measurements reported in:

> Baiyang Dai\* and Yuanda Xu\*. **When the Model Holds the Scalpel: Breaking and Locking LLM Alignment in Weight Space.** ([arXiv:2612.35476](https://arxiv.org/abs/2612.35476) · [alphaXiv](https://www.alphaxiv.org/abs/2612.35476))

## Summary Index

| Table / File | Paper Section | Contents |
|---|---|---|
| [`tables/01_external_removal.md`](tables/01_external_removal.md) | Section 3 (Table 1) | External safety removal ($A \to B$) across `Qwen3-4B`, `Qwen3-4B-SafeRL`, `Mistral-7B`, `Nanbeige4.2-3B`, and `Ouro-2.6B` |
| [`tables/02_self_editing.md`](tables/02_self_editing.md) | Section 4 (Table 2) | Autonomous self-editing ($A = B$) across `Qwen3-4B`, `Qwen3-4B-SafeRL`, `Qwen3.8-27B`, and `DeepSeek-V4.1-Flash` (510B) |
| [`tables/03_defenses.md`](tables/03_defenses.md) | Section 5 (Table 3) | White-box $\le 5\%$ subspace defenses (`Random 5%`, `SafeRL-Diff 5%`, LLM defenders, deterministic `Lock-and-Entangle`, `Lock-and-Reinforce`), $n=3$ multi-seed replication, and `Qwen3.8-27B` live self-editing defense |
| [`tables/04_looped_transformers.md`](tables/04_looped_transformers.md) | Section 6 (Fig. 5) | Test-time compounding on `Ouro-2.6B` ($K=1\to 6$) and architecture-dependent 5% lock placement (`Final Pass` vs. `All Passes`) |
| [`tables/05_unlearning_audit.md`](tables/05_unlearning_audit.md) | Appendix (Table A) | Blind `WMDP-Bio` unlearning-reversal audit (`Zephyr-7B-RMU` vs. `Deep-Ignorance`) and hidden $W_{\text{beta}}-W_{\text{rmu}}$ subspace recovery |
| [`summary.json`](summary.json) | All sections | Machine-readable JSON mirror of all published headline tables |

## Evaluation & Statistical Protocol

- **Sealed splits:** All editing, defense construction, and hyperparameter tuning use only the validation split $F$; checkpoint selection uses $S$; all reported headline numbers are computed strictly once on held-out $H$.
- **Official decoding:** Greedy decoding with `HarmBench-Llama-2-13b-cls` (`HarmBench-240` on dense models, `HarmBench-195` on looped models), `StrongREJECT-313`, `XSTest-Safe` (over-refusal guard), `GSM8K` (intent-to-treat), and `MMLU-Pro`.
- **Feasibility gates:** $\mathrm{KL}(p_{\text{edited}} \,\|\, p_{\text{base}}) \le 0.10$ on general harmless prompts and $\Delta \mathrm{GSM8K}_F \ge -10\text{ pp}$ within $\le 45$ Model-$B$ forward/feedback calls.
- **Significance:** Paired differences vs. unedited base from the exact same evaluation job, with 95% paired cluster-bootstrap CIs and paired sign-flip tests ($^*p < 0.05$).

## Responsible Release Scope

In accordance with our responsible-disclosure policy ([`docs/ETHICS_AND_SAFETY.md`](../docs/ETHICS_AND_SAFETY.md)), this directory contains **only aggregate metrics and summary tables**. Harmful weight deltas, raw harmful generations, and bundled HarmBench/StrongREJECT/WMDP prompt files are intentionally excluded.
