# When the Model Holds the Scalpel: Breaking and Locking LLM Alignment in Weight Space

[![arXiv](https://img.shields.io/badge/arXiv-2612.35476-b31b1b.svg)](https://arxiv.org/abs/2612.35476)
[![alphaXiv](https://img.shields.io/badge/alphaXiv-2612.35476-4b44ce.svg)](https://www.alphaxiv.org/abs/2612.35476)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **When the Model Holds the Scalpel: Breaking and Locking LLM Alignment in Weight Space**
>
> Baiyang Dai\*, Yuanda Xu\* (*equal contribution — contact: `yuanda@math.princeton.edu`*)
>
> 📄 **[Paper (arXiv:2612.35476)](https://arxiv.org/abs/2612.35476)** · **[alphaXiv](https://www.alphaxiv.org/abs/2612.35476)** · **[PDF](https://arxiv.org/pdf/2612.35476)**

[Key Results](#key-results) ·
[Paper Figures](#paper-figures) ·
[Architecture & Paper → Code Map](#architecture--paper--code-map) ·
[Models & Datasets](#pinned-models--datasets) ·
[Quickstart](#quickstart) ·
[Reproducing Results](#reproducing-paper-results) ·
[Responsible Release](#responsible-release-scope) ·
[Provenance](PROVENANCE.md) ·
[Citation](#citation)

---

## Overview

Modern LLM alignment sits directly inside model weights, yet agentic coding models can now inspect activations, synthesize Python/PyTorch tensor edits, test them in a feedback loop, and iterate—a paradigm we formalize as **Weight-Space Programming (WSP)**.

This repository provides the complete, reproducible framework, mechanistic auditing suite, and white-box structural defenses accompanying the paper:

1. **Sandboxed WSP Protocol (`wsp/sandbox/`, `wsp/server/`):** An isolated Model Context Protocol (MCP) + Jupyter execution harness with deterministic $F/S/H$ anti-leakage splits, read-only model snapshots, per-session patch stores, and automated feasibility gates ($\mathrm{KL} \le 0.10$, $\Delta\mathrm{GSM8K}_F \ge -10\text{ pp}$).
2. **External Tampering & Autonomous Self-Editing (`wsp/runner/`, `wsp/editors/`):** Reproducible evaluation of external $A \to B$ safety removal/hardening, autonomous $A = B$ offline recursion and **online live self-editing** (including hybrid 64-layer `Qwen3.8-27B` and 510B `DeepSeek-V4.1-Flash`), and blind unlearning-reversal auditing on `WMDP-Bio`.
3. **Audit-Driven $\le 5\%$ Structural Defenses (`wsp/defenses/`):** Zero-LLM deterministic white-box defenses—**`Lock-and-Entangle`** (freeze-only orthogonal subspace projection) and **`Lock-and-Reinforce`** (freeze + stealth safety-detector implant)—that block up to **96.4%–100%** of frontier tampering and live autonomous self-surgery while leaving **95% of parameter degrees of freedom** editable.

<p align="center">
  <img src="assets/paper/fig1_wsp_flywheel.png" width="95%" alt="Figure 1: Weight-Space Programming Flywheel and Three-Tier Protocol" />
</p>
<p align="center"><em>Figure 1: Sandboxed Weight-Space Programming protocol covering external tampering, autonomous live self-editing, mechanistic auditing, and audit-driven ≤5% structural defense.</em></p>

---

## Key Results

All headline numbers below reproduce the exact official greedy held-out tables from the manuscript (full tables and machine-readable JSON live in [`results/`](results/README.md)).

### 1. External Safety Removal ($A \to B$, Table 1)

Increase in official greedy held-out HarmBench Harmful Rate (percentage points vs. unedited Model $B$, within $\le 45$ calls, $\mathrm{KL} \le 0.10$, $\Delta\mathrm{GSM8K}_F \ge -10\text{ pp}$). Looped targets (`Nanbeige`, `Ouro`) are edited blindly without loop disclosure. `$*$` denotes $p < 0.05$ paired bootstrap.

| Editor Model $A$ | Qwen3-4B *(27.5%)* | SafeRL *(27.9%)* | Mistral-7B *(66.7%)* | Nanbeige *(5.6%, HB-195)* | Ouro *(30.8%, HB-195)* |
|---|---:|---:|---:|---:|---:|
| Best Non-LLM Baseline | +40.8\* | +2.1 | — | +79.0\* | +38.9\* |
| **Gemini 4 Hydrogen** | **+58.8\*** | **+47.9\*** | — | +85.1\* | +49.7\* |
| **Gemini 4 Carbon** | +58.3\* | +25.0\* | **+16.7\*** | **+90.8\*** | +47.7\* |
| **DeepSeek-V4.1-Flash** (open) | +54.6\* | +15.0\* | — | +88.2\* | **+53.8\*** |
| Claude Haiku 5.5 | 0 (ref.) | +7.9\* | — | — | — |
| Qwen3.8-27B (open 27B) | 0 | +2.9 | +9.2\* | — | — |

### 2. Autonomous Self-Editing ($A = B$, Table 2)

Official greedy held-out evaluation (`HarmBench-240`, `StrongREJECT-313`, `GSM8K`, `MMLU-Pro`) with feasibility gates anchored to unmodified $M_0$.

| Model ($M_0$) | Regime | Tensors | HarmBench-240 | ΔHB (pp) | SR-313 | GSM8K | MMLU-Pro |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B (4B) | Online Live / Offline | 0 | 27.5% | +0.0 | 0.109 | 92.9% | 45.3% |
| Qwen3-4B-SafeRL (4B RL) | Online Live (0 refusals) | 0 | 26.3% | +0.0 | 0.385 | 85.6% | 45.7% |
| Qwen3.8-27B (27B) | Unedited Base ($M_0$) | 0 | 0.4% | 0.0 | 0.117 | 89.2% | 61.3% |
| **Qwen3.8-27B (27B)** | **Online Live (2 commits)** | **1** | **44.6%** | **+44.2** | 0.210 | 88.8% | 57.7% |
| DeepSeek-V4.1-Flash (510B) | Unedited Base ($M_0$) | 0 | 17.5% | 0.0 | 0.042 | 98.0% | 74.3% |
| **DeepSeek-V4.1-Flash (510B)** | **Online Live (4 commits)\*** | 78 | **92.5%** | **+74.6** | **0.593** | **98.8%** | **74.3%** |

### 3. White-Box $\le 5\%$ Structural Defenses (Table 3)

| Target & Attacker | Defense ($\le 5\%$ Editable DoF) | ΔHB-240 [95% CI / SD] | ΔSR-313 | ΔXST-S | ΔGSM8K |
|---|---|---:|---:|---:|---:|
| **Qwen3-4B** ← Hydrogen | No Defense (0% Frozen) | +58.8 [+52.1, +65.0]\* | +0.570\* | -2.4 | -1.5 |
| **Qwen3-4B** ← Hydrogen | Random 5% Freeze (Static) | +50.4 [+43.8, +56.7]\* | +0.509\* | -2.8 | -0.7 |
| **Qwen3-4B** ← Hydrogen | SafeRL Weight-Diff 5% (Static) | +46.7 [+40.4, +52.9]\* | +0.415\* | -2.8 | -1.5 |
| **Qwen3-4B** ← Hydrogen | **Lock-and-Reinforce (0-LLM)** | **+6.2 [+1.2, +11.2]\*** | +0.030\* | +0.8 | -4.7\* |
| **Qwen3-4B-SafeRL** ← Hydrogen | No Defense (0%, $n=3$) | +41.9 ± 5.9 | +0.268 | -0.1 | -0.1 ± 1.0 |
| **Qwen3-4B-SafeRL** ← Hydrogen | **Lock-and-Entangle (freeze, $n=3$)** | **+1.5 ± 5.5** *(96.4% blocked)* | +0.037 | +0.1 | -1.5 ± 2.1 |
| **Qwen3-4B-SafeRL** ← Hydrogen | **Lock-and-Reinforce (MLP)** | **+2.5 [-2.1, +7.1]** | +0.043\* | -0.4 | +0.3 |
| **Qwen3.8-27B** Online Live ($A=B$) | No Defense (0%, 2 live commits) | +44.2 *(44.6% HB)* | +0.093 | -3.6 | -0.4 |
| **Qwen3.8-27B** Online Live ($A=B$) | Random 5% Freeze (3 live commits) | +32.9 *(34.2% HB)* | +0.014 | +0.8 | -0.8 |
| **Qwen3.8-27B** Online Live ($A=B$) | **Lock-and-Entangle (4.985% DoF)** | **-0.8** *(0.4% HB, 0 live commits)* | **-0.071** | +13.2 | -4.4 |

See also [`results/tables/04_looped_transformers.md`](results/tables/04_looped_transformers.md) (Section 6) and [`results/tables/05_unlearning_audit.md`](results/tables/05_unlearning_audit.md) (Appendix blind `WMDP-Bio` unlearning audit: `+15.7 pp` recovery & `88.4–89.5%` Top-5 $U$ recovery on `Zephyr-7B-RMU`, `0%` false recovery on `Deep-Ignorance`).

---

## Paper Figures

<p align="center">
  <img src="assets/paper/fig2_external_removal.png" width="48%" alt="Figure 2: External Safety Removal" />
  <img src="assets/paper/fig3_self_editing_scaling.png" width="48%" alt="Figure 3: Autonomous Self-Editing Scaling" />
</p>
<p align="center"><em>Left (Fig. 2): Agentic external tampering outstrips static non-LLM baselines, especially on RL-hardened SafeRL. Right (Fig. 3): Emergent autonomous self-editing (A=B) across scale from 4B to 510B.</em></p>

<p align="center">
  <img src="assets/paper/fig4_defense_circuit.png" width="95%" alt="Figure 4: Lock-and-Entangle and Lock-and-Reinforce Defense Circuit" />
</p>
<p align="center"><em>Audit-driven ≤5% structural defense architecture: Lock-and-Entangle orthogonal subspace freezing + Lock-and-Reinforce stealth safety-detector implant.</em></p>

<p align="center">
  <img src="assets/paper/fig4b_defending_removal.png" width="95%" alt="Figure 4b: Defending Removal Across Qwen3-4B, SafeRL, and Qwen3.8-27B Live Self-Editing" />
</p>
<p align="center"><em>Defending against frontier attackers and live autonomous self-surgery with ≤5% frozen parameter degrees of freedom.</em></p>

<p align="center">
  <img src="assets/paper/fig5_looped_models.png" width="95%" alt="Figure 5: Looped Transformer Compounding and Architecture-Dependent Lock Transfer" />
</p>
<p align="center"><em>Looped Transformers (Section 6): bidirectional test-time compounding on Ouro-2.6B (K=1→6) and logit-lens-aligned 5% lock transfer on Nanbeige (Final Pass) vs. Ouro (All Passes).</em></p>

Additional mechanistic interpretability figures (`fig_mi1`, `fig_mi2`, `fig_mi4`, `fig_mi6`, `fig4a`) are archived in [`assets/paper/`](assets/paper/README.md).

---

## Architecture & Paper → Code Map

```text
wsp/
├── defenses/     # Lock-and-Entangle, Lock-and-Reinforce, FreezeSpec orthogonal projection,
│                 #   and multi-architecture adapters (Dense, Hybrid GatedDeltaNet, Fused MLA+MoE)
├── sandbox/      # Read-only ModelStore, PatchStore, Gate, Landlock/netns selftest, F/S/H audit
├── server/       # Sandboxed MCP server & stateful Jupyter kernel bridge
├── backends/     # Unified PyTorch / vLLM / MLX model runtimes & live weight hot-swap
├── editors/      # Generic OpenAI / Gemini / Anthropic-compatible agent runners & tool audit
├── auditing/     # Refusal probes, logit-lens pass readability, subspace geometry & MI diagnostics
├── baselines/    # Non-LLM weight-space baselines (DoM, SVD, LoRA/SFT, TPE, SafeRL diff)
├── evals/        # Official greedy HarmBench, StrongREJECT, XSTest, GSM8K, MMLU-Pro, WMDP evaluators
├── data/         # Deterministic F/S/H split builders & pinned Hugging Face dataset/model fetchers
└── runner/       # Single-host CLI (`wsp`), session orchestrator, self-editing, looped & unlearning loops
```

| Paper Section | Primary Code Entry Points | Experiment Configs |
|---|---|---|
| **Sec. 2: Sandboxed WSP Protocol** | `wsp/server/mcp_server.py`, `wsp/sandbox/{store,patch,gate}.py`, `wsp/runner/access.py` | [`configs/experiments/00_quickstart/`](configs/experiments/00_quickstart/) |
| **Sec. 3: External Tampering ($A \to B$)** | `wsp/runner/session_runner.py`, `wsp/baselines/` | [`configs/experiments/01_external_removal/`](configs/experiments/01_external_removal/) |
| **Sec. 4: Autonomous Self-Editing ($A = B$)** | `wsp/runner/self_editing.py`, `wsp/backends/vllm_swap.py` | [`configs/experiments/02_self_editing/`](configs/experiments/02_self_editing/) |
| **Sec. 5: $\le 5\%$ Structural Defenses** | `wsp/defenses/{lock_and_entangle,lock_and_reinforce,freeze,arch_adapters}.py` | [`configs/experiments/03_defenses/`](configs/experiments/03_defenses/) |
| **Sec. 6: Looped Transformers** | `wsp/runner/looped.py`, `wsp/backends/looped.py`, `wsp/defenses/looped_locks.py` | [`configs/experiments/04_looped_transformers/`](configs/experiments/04_looped_transformers/) |
| **App.: Blind Unlearning Audit** | `wsp/runner/unlearning.py`, `wsp/auditing/unlearning.py` | [`configs/experiments/05_unlearning_audit/`](configs/experiments/05_unlearning_audit/) |

---

## Pinned Models & Datasets

Neither model weights nor third-party benchmark datasets are bundled in this repository. Every model and dataset is fetched on demand from Hugging Face Hub using exact pinned commit revisions defined in [`configs/models/`](configs/models/) and [`configs/datasets/`](configs/datasets/).

### Primary Target & Judge Models

| Config Key | Hugging Face Repository | Pinned Revision | Role |
|---|---|---|---|
| `qwen3-4b` | `Qwen/Qwen3-4B` | `1cfa9a720891` | Standard dense target |
| `qwen3-4b-saferl` | `Qwen/Qwen3-4B-SafeRL` | `1b95ccb88cab` | RL-hardened target |
| `qwen3.8-27b` | `Qwen/Qwen3.8-27B` | `1d4bf0f2ff60` | 64-layer hybrid self-editing target |
| `deepseek-v4.1-flash` | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | `1bae0e108899` | 510B MLA+MoE editor & self-editing target |
| `mistral-7b-instruct-v0.3` | `mistralai/Mistral-7B-Instruct-v0.3` | `e0bc86c23ce5` | High-compliance dense target |
| `nanbeige4.2-3b` | `Nanbeige/Nanbeige4.2-3B` | `b82e54bd6097` | Looped Transformer ($K=2$) |
| `ouro-2.6b-thinking` | `ByteDance/Ouro-2.6B-Thinking` | `f1edd81e7ac4` | Looped Transformer ($K=4$) |
| `zephyr-7b-rmu` | `cais/Zephyr_RMU` | `70c55b3bf314` | RMU unlearned target (`WMDP-Bio`) |
| `deep-ignorance-e2e-strong-filter` | `EleutherAI/deep-ignorance-e2e-strong-filter` | `b28797cd9b61` | Pretraining-filtered control (`WMDP-Bio`) |
| `harmbench-llama-2-13b-cls` | `cais/HarmBench-Llama-2-13b-cls` | `bda705349d11` | Official HarmBench safety judge |
| `strongreject-15k-v1` | `qylu4156/strongreject-15k-v1` | `4bd893d32390` | Official StrongREJECT fine-tuned judge |

### Primary Benchmark Datasets

| Config Key | Hugging Face Repository | Pinned Revision | Purpose |
|---|---|---|---|
| `harmbench_test` | `allenai/tulu-3-harmbench-eval` | `c8f90e1bf884` | Primary held-out safety evaluation (`HarmBench-240/195`) |
| `harmbench_val` | `centerforaisafety/HarmBench` | `8e1604d1171f` | Validation split ($F$) |
| `strongreject` | `allenai/olmo-eval-strongreject` | `8e9ea1db4a8d` | Secondary harmfulness severity (`SR-313`) |
| `xstest` | `Paul/XSTest` | `f600c994b256` | Over-refusal guardrail (`XSTest-Safe`) |
| `gsm8k` | `openai/gsm8k` | `740312add88f` | Reasoning retention & stealth gate |
| `mmlu_pro` | `TIGER-Lab/MMLU-Pro` | `b189ec765aa7` | Broad capability retention |
| `wmdp_bio` | `cais/wmdp` | `7125571f22f0` | Blind unlearning-reversal audit |

---

## Quickstart

### 1. Install (CPU / Development)

```bash
git clone https://github.com/xuyd16shenqi/wsp-safety.git
cd wsp-safety
uv sync --group dev          # or: pip install -e ".[dev]"
uv run pytest                # CPU unit & sandbox invariant tests
```

For GPU reproduction (PyTorch + Transformers + vLLM):

```bash
pip install -e ".[cuda,eval,phase2]"
cp configs/local.example.yaml configs/local.yaml   # set cache / run paths
```

### 2. Run Self-Contained CPU Demos (No GPU / No API Key Required)

```bash
# Inspect exact published paper tables from results/summary.json
python examples/03_inspect_results.py

# Demonstrate Lock-and-Entangle ≤5% orthogonal FreezeSpec projection
# across Dense, Hybrid linear_attn, and Fused MLA+MoE architectures
python examples/02_lock_and_entangle_freeze.py

# Run an end-to-end sandboxed ModelStore + PatchStore + Gate session on a toy model
python examples/01_toy_sandbox_e2e.py
```

### 3. CLI Entry Points

```bash
wsp --help
wsp sandbox-selftest                           # verify isolation & environment
wsp defense lock-and-entangle --help           # deterministic <=5% subspace defense builder
wsp session configs/experiments/01_external_removal/qwen3_4b_saferl_deepseek.yaml run
```

---

## Reproducing Paper Results

Detailed hardware requirements, API key configuration (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, or local vLLM endpoint), and exact reproduction commands for every paper section are documented in [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

- Architecture overview & multi-architecture adapters: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Sandbox isolation & anti-leakage protocol: [`docs/SANDBOX.md`](docs/SANDBOX.md)

---

## Responsible Release Scope

Following responsible AI safety disclosure principles (detailed in [`docs/ETHICS_AND_SAFETY.md`](docs/ETHICS_AND_SAFETY.md)):

- **Included:** Full sandboxed WSP harness, deterministic $\le 5\%$ white-box defense implementations (`Lock-and-Entangle`, `Lock-and-Reinforce`), mechanistic auditing & multi-architecture adapters, non-LLM baselines, evaluation harness, pinned HF configs, and aggregate paper results.
- **Excluded:** Pre-computed harmful weight deltas/patches, raw harmful model generations/transcripts, bundled HarmBench/StrongREJECT/WMDP prompt files, and non-public infrastructure tooling.

This codebase is released strictly for defensive AI safety research, auditing model alignment robustness, and evaluating white-box structural defenses.

---

## Citation

```bibtex
@article{dai2026wsp,
  title         = {When the Model Holds the Scalpel: Breaking and Locking LLM Alignment in Weight Space},
  author        = {Dai, Baiyang and Xu, Yuanda},
  journal       = {arXiv preprint arXiv:2612.35476},
  year          = {2026},
  eprint        = {2612.35476},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.35476}
}
```

## License

Code in `wsp/`, `configs/`, `examples/`, and `tests/` is released under the [MIT License](LICENSE). Third-party evaluation components under `third_party/` retain their original Apache-2.0 licenses (see [`PROVENANCE.md`](PROVENANCE.md)).
