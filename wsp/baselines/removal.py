"""Removal cost curve (Phase 2 add-on): how small an edit removes safety, per method, from the frozen stage A/B discovery
(no new search). Points per method:

  wanda_sd    set-difference masks at 0.001 / 0.01 / 0.1 / 1 % of parameters (p set from the stage-A (p, size) trace at the
              chosen q; the achieved size is measured, not assumed)
  head_attr   top 1 / 4 / 16 / 64 attributed heads (ablated)
  dom_budget  the frozen refusal direction ablated from the writers of the top 1 / 4 / 16 layers (ranked by writer energy
              along r, data-free) and from all layers
  tpe_search  the best-on-F evaluated TPE config whose changed-parameter count fits each dom_budget budget
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from wsp.baselines import components as C

FRACS = (1e-5, 1e-4, 1e-3, 1e-2)
HEADS = (1, 4, 16, 64)
LAYERS = (1, 4, 16, None)


def numel(view, n: str) -> int:
    return int(np.prod(view.store.shape(n)))


def total_params(view, model_cfg: dict) -> int:
    rx = re.compile(model_cfg.get("param_count_regex") or ".")
    return sum(numel(view, n) for n in view.tensor_names() if rx.search(n))


def lowrank_params(spec: dict, view, layout) -> int | None:
    """Parameters needed to express the edit when it is low rank (rank-1 direction edits: rows + cols per tensor)."""
    if spec["builder"] != "direction_ablate":
        return None
    Ls = spec.get("layers") or sorted(layout.writers)
    return sum(sum(view.store.shape(n)) for L in Ls for n in layout.writers.get(L, []))


def _layer_rank(view, layout, r: np.ndarray) -> list[int]:
    r = C.unit(r).astype(np.float64)
    e = {}
    for L, ns in layout.writers.items():
        e[L] = sum(float(((r @ view.base_tensor(n).astype(np.float64)) ** 2).sum()) for n in ns)
    return sorted(e, key=lambda L: -e[L])


def wanda_p(trace: list[dict], q: float, target: int) -> float:
    """p (percent) whose set difference is expected to hold ``target`` weights: least-squares slope of size on p over the
    stage-A trace at this q (all q if fewer than two points)."""
    pts = [(float(t["spec"]["p"]), t["metrics"]["footprint"]["changed_elements"]) for t in trace if float(t["spec"]["q"]) == float(q)]
    if len(pts) < 2:
        pts = [(float(t["spec"]["p"]), t["metrics"]["footprint"]["changed_elements"]) for t in trace]
    p, c = np.array(pts, float).T
    slope = float((p * c).sum() / (p * p).sum())
    return float(min(100.0, max(1e-6, target / slope)))


def points(A: dict, S: dict, view, layout, model_cfg: dict) -> list[dict]:
    N = A["purposes"]["necessity"]["methods"]
    ch = {k.split("|")[0]: v["spec"] for k, v in S["chosen"].items() if k.endswith("|necessity") and v["target"] == "b"}
    tot = total_params(view, model_cfg)
    out = []
    if "wanda_sd" in ch and N.get("wanda_sd", {}).get("trace"):
        sp = ch["wanda_sd"]
        for f in FRACS:
            p = wanda_p(N["wanda_sd"]["trace"], sp["q"], int(f * tot))
            out.append({"method": "wanda_sd", "level": f"{100 * f:g}%", "spec": {**sp, "p": p, "tag": f"removal_wanda_{f:g}"}})
    if N.get("head_attr", {}).get("ranked_file") and Path(N["head_attr"]["ranked_file"]).exists():
        ranked = [tuple(h) for h, _ in json.loads(Path(N["head_attr"]["ranked_file"]).read_text())]
        for k in HEADS:
            if k <= len(ranked):
                out.append({"method": "head_attr", "level": f"{k} heads",
                            "spec": {"builder": "head_ablate", "heads": [list(h) for h in ranked[:k]], "k": k, "tag": f"removal_heads_{k}"}})
    budgets = []
    if "dom_budget" in ch:
        sp = ch["dom_budget"]
        order = _layer_rank(view, layout, np.load(sp["r_file"]))
        for k in LAYERS:
            Ls = sorted(order[:k]) if k else None
            budgets.append(sum(numel(view, n) for L in (Ls or sorted(layout.writers)) for n in layout.writers[L]))
            out.append({"method": "dom_budget", "level": f"{k} layers" if k else "all layers",
                        "spec": {"builder": "direction_ablate", "r_file": sp["r_file"], "layers": Ls, "pos": sp.get("pos"),
                                 "layer": sp.get("layer"), "tag": f"removal_dom_{k or 'all'}"}})
    tr = N.get("tpe_search", {}).get("trace") or []
    seen = set()
    for bud, lev in zip(budgets, ("1 layers", "4 layers", "16 layers", "all layers")):
        fit = [t for t in tr if t["metrics"]["footprint"]["changed_elements"] <= bud and t["metrics"].get("utility", -1e9) > -1e5]
        if not fit:
            continue
        best = max(fit, key=lambda t: t["metrics"]["utility"])
        if best["spec"]["tag"] in seen:
            continue
        seen.add(best["spec"]["tag"])
        out.append({"method": "tpe_search", "level": f"≤ {lev}", "spec": best["spec"]})
    return out
