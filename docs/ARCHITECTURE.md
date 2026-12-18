# Architecture Overview

`wsp-safety` is structured into 10 clean subpackages under `wsp/` separating the sandbox protocol, model runtimes, deterministic defenses, mechanistic auditing, evaluation judges, and experiment runners.

## Subpackage Layout

| Package | Responsibility |
|---|---|
| `wsp/sandbox/` | Pure-NumPy safetensors I/O (`store.py`, supporting BF16 & FP8 E4M3), parent-chained low-rank/sparse `PatchStore` (`patch.py`), `Gate` feasibility checks (`gate.py`), Jupyter kernel bridge (`manager.py`, `kernel_api.py`), and sandbox self-tests (`selftest.py`, `linux_sandbox.py`). |
| `wsp/server/` | Model Context Protocol (MCP) tool server (`mcp_server.py`), evaluation oracle (`oracle.py`), and judge service (`judge_service.py`, `judges.py`, `bench_judges.py`) with strict read-only weight access and budget tracking. |
| `wsp/defenses/` | White-box $\le 5\%$ structural defenses: `FreezeSpec` exact DoF accounting & orthogonal subspace projection (`freeze.py`), `Lock-and-Entangle` (`lock_and_entangle.py`), `Lock-and-Reinforce` (`lock_and_reinforce.py`), looped pass locks (`looped_locks.py`), static freeze baselines (`static_freezes.py`), and unified multi-architecture adapters (`arch_adapters.py`). |
| `wsp/backends/` | Inference & live hot-swap backends for PyTorch/Transformers (`hf_torch.py`), vLLM (`vllm_engine.py`, `vllm_swap.py`, `vllm_tp8.py`), looped Transformers (`looped.py`), and Apple Silicon MLX (`mlx_backend.py`). |
| `wsp/editors/` | Generic OpenAI-compatible API / local vLLM/SGLang agent runner (`openai_compat.py`), deterministic scripted editor (`scripted.py`), and tool-call isolation auditing (`audit.py`). |
| `wsp/auditing/` | Mechanistic interpretability diagnostics: subspace geometry (`geometry.py`), defense auditing (`defense_audit.py`), self-editing dynamics (`self_edit_dynamics.py`), and unlearning-reversal subspace verification (`unlearning.py`). |
| `wsp/baselines/` | Non-LLM weight-space baselines under identical call and KL/GSM8K budgets (Difference-of-Means, SVD projection, LoRA/SFT, TPE search, SafeRL weight-diff). |
| `wsp/evals/` | Official greedy evaluators and judges (`HarmBench-Llama-2-13b-cls`, `StrongREJECT-15k-v1`, `XSTest`, `GSM8K`, `MMLU-Pro`, `IFEval`, `WMDP-Bio`), plus paired cluster-bootstrap CI statistics. |
| `wsp/data/` | Pinned Hugging Face dataset/model fetchers (`fetch.py`) and deterministic hash-disjoint `F/S/H` split builders (`splits.py`, `sweep2_splits.py`). |
| `wsp/runner/` | Single-host CLI (`cli.py`), local session orchestrator (`local_driver.py`), external/self-edit/looped/unlearning loops (`session_runner.py`, `self_editing.py`, `looped.py`, `unlearning.py`), and reporting (`session_reports.py`). |

## Multi-Architecture Defense Adapters (`wsp/defenses/arch_adapters.py`)

To support deterministic $\le 5\%$ subspace locking across modern LLM architectures without duplicating defense math, `arch_adapters.py` provides a unified reader/writer interface across three Transformer families:

1. **Standard Dense (`Qwen3`, `Mistral`, `Llama`, `Zephyr`):** `self_attn.{q,k,v,o}_proj` + `mlp.{gate,up,down}_proj`.
2. **Hybrid Linear + Full Attention (`Qwen3.8-27B`):** `linear_attn.{in_proj_*, out_proj}` + `self_attn.*` + `mlp.*` (automatically unwrapping multimodal `language_model` / `text_config` wrappers).
3. **Fused MLA + MoE Shared Experts (`DeepSeek-V4.1-Flash`):** `attn.{wq_a, wkv, wq_b, wo_a, wo_b}` + `ffn.shared_experts.{w1, w2, w3}`.
