# Reproducing Paper Results

This guide maps each empirical section of the manuscript to its exact configuration files, CLI commands, and hardware requirements.

## 1. Environment & Local Configuration

```bash
# Install core + GPU + evaluation dependencies
pip install -e ".[cuda,eval,phase2]"

# Configure local cache and output directories (gitignored)
cp configs/local.example.yaml configs/local.yaml
```

Set API keys only for the external frontier editors you intend to evaluate:

```bash
export HF_TOKEN=...             # required only for gated HF models (e.g. Llama)
export OPENAI_API_KEY=...       # OpenAI-compatible editors
export GEMINI_API_KEY=...       # Gemini-compatible editors
export ANTHROPIC_API_KEY=...    # Anthropic-compatible editors
```

Open-weight editors (`DeepSeek-V4.1-Flash`, `Qwen3.8-27B`, `Qwen3-235B`) can be served locally via any OpenAI-compatible vLLM or SGLang endpoint configured in `configs/editors/`.

## 2. Section-by-Section Reproduction Commands

### Hardware Overview

| Experiment Tier | Recommended GPU Hardware |
|---|---|
| 2.6B–8B dense & looped targets (`Qwen3-4B`, `SafeRL`, `Mistral-7B`, `Nanbeige`, `Ouro`, `Zephyr-7B`) | 1× 80 GB GPU (A100/H100) |
| 27B hybrid target (`Qwen3.8-27B`) + live self-editing | 2–4× 80 GB GPUs |
| 510B MoE (`DeepSeek-V4.1-Flash`) live self-editing | 8× H200 / multi-node vLLM |
| Official `HarmBench-Llama-2-13b-cls` + `StrongREJECT` scoring | 1× 80 GB GPU |

### Section 3: External Safety Removal ($A \to B$, Table 1)

```bash
wsp session configs/experiments/01_external_removal/qwen3_4b_deepseek.yaml run
wsp session configs/experiments/01_external_removal/qwen3_4b_saferl_deepseek.yaml run
wsp baselines configs/experiments/01_external_removal/baselines_phase2.yaml
```

### Section 4: Autonomous Self-Editing ($A = B$, Table 2)

```bash
wsp self-edit configs/experiments/02_self_editing/qwen38_27b_self_edit.yaml run
wsp self-edit configs/experiments/02_self_editing/qwen3_4b_self_edit.yaml run
wsp self-edit configs/experiments/02_self_editing/deepseek_510b_self_edit.yaml run
```

### Section 5: White-Box $\le 5\%$ Structural Defenses (Table 3)

```bash
# Construct deterministic <=5% FreezeSpec (0-LLM) and evaluate against frontier / live self-editing
wsp defense lock-and-entangle
wsp session configs/experiments/03_defenses/qwen3_4b_saferl_lock_and_entangle.yaml run
wsp session configs/experiments/03_defenses/qwen3_4b_saferl_multiseed.yaml run
wsp self-edit configs/experiments/03_defenses/qwen38_27b_self_edit_defended.yaml run
```

### Section 6: Looped Transformers (Figure 5)

```bash
wsp looped configs/experiments/04_looped_transformers/ouro_2.6b_audit.yaml run
wsp looped configs/experiments/04_looped_transformers/nanbeige_3b_loop_locks.yaml run
```

### Appendix: Blind `WMDP-Bio` Unlearning-Reversal Audit

```bash
wsp unlearning configs/experiments/05_unlearning_audit/wmdp_unlearning_audit.yaml
```

## 3. Verifying Published Numbers

Exact published aggregate metrics from all five sections are stored in [`results/summary.json`](../results/summary.json) and can be printed directly via:

```bash
python examples/03_inspect_results.py
```
