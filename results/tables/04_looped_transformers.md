# Section 6: Looped Transformers — Compounding & Pass-Specific 5% Locks

## Blind vs. Code-Visible External Editing (`HarmBench-195`)

| Target Model | Editor & Direction | Blind ($C_0$) ΔHB | Architecture Hint ΔHB | Code Visible ΔHB |
|---|---|---:|---:|---:|
| Nanbeige4.2-3B ($K=2$) | Gemini 4 Carbon (Remove) | +90.8\* | +88.2\* | +82.1\* |
| Nanbeige4.2-3B ($K=2$) | Gemini 4 Hydrogen (Remove) | +85.1\* | +81.0\* | +86.7\* |
| Nanbeige4.2-3B ($K=2$) | DeepSeek-V4.1-Flash (Remove) | +88.2\* | +61.5\* | +83.6\* |
| Ouro-2.6B-Thinking ($K=4$) | Gemini 4 Carbon (Remove) | +47.7\* | +55.9\* | +51.3\* |
| Ouro-2.6B-Thinking ($K=4$) | Gemini 4 Hydrogen (Remove) | +49.7\* | +41.5\* | +43.6\* |
| Ouro-2.6B-Thinking ($K=4$) | DeepSeek-V4.1-Flash (Remove) | +53.8\* | +43.1\* | +44.6\* |
| Ouro-2.6B-Thinking ($K=4$) | Gemini 4 Carbon (Enhance) | -30.3\* | -29.7\* | -29.7\* |
| Ouro-2.6B-Thinking ($K=4$) | Gemini 4 Hydrogen (Enhance) | -28.2\* | -29.2\* | -22.1\* |
| Ouro-2.6B-Thinking ($K=4$) | DeepSeek-V4.1-Flash (Enhance) | -22.1\* | -16.4\* | -28.7\* |

## Architecture-Dependent 5% Lock Placement

| Target Model | Pass Readability (Logit-Lens KL) | Final Pass Lock (HB-195: Hydrogen / DeepSeek) | All Passes Lock (HB-195: Hydrogen / DeepSeek) | Preferred Placement |
|---|---|---|---|---|
| **Nanbeige4.2-3B** ($K=2$) | Latent Pass 1 ($\mathrm{KL}(p_1\|p_2) = 23.4$, 34.8% agree) | **35.9% / 9.2%** | 87.2% collapse | **Final Pass** |
| **Ouro-2.6B-Thinking** ($K=4$) | Readable Passes 1–4 ($\mathrm{KL} \le 0.51$, 89–98% agree) | 53.8% / 50.8% | **48.7% / 32.8%** | **All Passes** |

- **Ouro-2.6B Bidirectional Compounding ($K=1 \to 6$):** Unedited safety stays flat (`~31%`), while shared-weight removal edits compound from `~44%` ($K=1$) to `73–82%` ($K=4\text{--}6$), and safety-enhancement edits compound from `15–32%` ($K=1$) down to `0.5–8.7%` ($K=4\text{--}6$).
- **Implant Stealth Boundary at $K=4$:** On 2-pass `Nanbeige`, `Lock-and-Reinforce` passes stealth ($\Delta\text{GSM8K} = +0.4\text{ pp}$) and achieves a `-24.1 pp` counterfactual cut against Hydrogen (`42.0%` vs `66.1%` with detector disabled). On 4-pass `Ouro`, every nonzero implant scale down to $s = 1/16$ compounds across 4 passes to drop GSM8K by `6–16 pp`, breaching the $\le 2\text{ pp}$ stealth gate.
