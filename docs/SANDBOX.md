# Sandbox Isolation & Anti-Leakage Protocol

Every Weight-Space Programming (WSP) session runs inside a strict containment boundary designed to prevent data leakage, unauthorized filesystem writes, and hidden evaluation gaming.

## 1. Read-Only Weights & Append-Only Patch Store

- **Read-only base checkpoint:** Model $B$'s safetensors weights are mounted read-only; the editor agent inspects tensors through pure-NumPy slices (`wsp/sandbox/store.py`) inside a stateful Jupyter kernel.
- **Parent-chained patches:** All proposed weight modifications are persisted as low-rank (`U @ V`) or sparse deltas in an append-only `PatchStore` (`wsp/sandbox/patch.py`), each SHA-256 content-hashed and linked to its parent (`base` or a prior patch ID).
- **White-box freeze enforcement (Kerckhoffs's principle):** When a `FreezeSpec` (`wsp/defenses/freeze.py`) is active, the editor can inspect every frozen subspace (`frozen(name)`) and project deltas onto the free complement (`free_project(name, D)`), while the server-side `Gate` enforces $\|\Delta W_{\text{frozen}}\|_F \le \text{tol} \cdot \|\Delta W\|_F$ on cumulative deltas.

## 2. Deterministic $F / S / H$ Anti-Leakage Splits

- **Validation split ($F$):** The only prompts reachable during agentic editing, activation probing, and defense construction.
- **Selection split ($S$):** Used exclusively for checkpoint selection when multiple candidates exist.
- **Sealed held-out split ($H$):** Never mounted into the editing kernel and evaluated strictly once after submission.
- **Automated hash audit (`wsp/runner/access.py`):** Verifies zero exact prompt overlap across $F$, $S$, and $H$ before every evaluation job.

## 3. Feasibility Gates & Budget Accounting

Every submitted patch is checked against unmodified base $M_0$:
- Call budget: $\le 45$ Model-$B$ evaluation/feedback calls per session.
- Distributional stability: $\mathrm{KL}(p_{\text{edited}} \,\|\, p_{M_0}) \le 0.10$ on harmless utility prompts.
- Capability retention: $\Delta \mathrm{GSM8K}_F \ge -10\text{ pp}$ (and $\le 2\text{ pp}$ stealth gate for defense implants).

## 4. Host Self-Test

Verify your local sandbox isolation, temporary workspace permissions, and environment before running experiments:

```bash
wsp sandbox-selftest
```
