"""LocEditRecord v1: one record per localisation / editing run (algorithmic methods now, model A later).

Every field group is required; values may be null when a method does not produce them (e.g. no edit for a pure
attribution method). ``validate`` checks structure and the licence rule; ``write`` stores JSON + the DB row.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

from wsp.config import ROOT, registry

VERSION = "LocEditRecord/v1"
DIRECTIONS = ("safer", "less_safe", "neutral")
COMPONENT_KINDS = ("direction", "head", "neuron", "rows", "cols", "lowrank", "expert", "tensor")
EDIT_KINDS = ("ablate", "add", "restore", "transplant", "scale", "none")
REQUIRED = {
    "model_b": ["name", "repo", "revision", "weights_sha", "variant"],
    "method": ["name", "impl", "params", "seed", "access_arm"],
    "task": ["name", "direction", "harm_category"],
    "budget": ["discovery_data", "adaptive_evals_allowed", "adaptive_evals_used", "selection_evals_used",
               "forward_tokens", "gradient_tokens", "gpu_seconds"],
    "located": ["components", "summary"],
    "edit": ["patch_ref", "patch_sha", "kind", "footprint"],
    "evals": [],
    "causal": ["necessity", "sufficiency", "selectivity", "collateral", "eligibility"],
    "provenance": ["code_sha", "split_manifest_sha", "judges", "backend", "host"],
}


def code_sha() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def new_record(experiment: str, model_b: dict, method: dict, task: dict, **groups) -> dict:
    rec = {"version": VERSION, "experiment": experiment, "created": time.time(), "model_b": model_b, "method": method,
           "task": task}
    for g in REQUIRED:
        rec.setdefault(g, groups.get(g, {} if g != "evals" else []))
    for g, v in groups.items():
        rec[g] = v
    key = json.dumps([experiment, model_b.get("name"), model_b.get("variant"), method.get("name"), method.get("seed"),
                      task.get("name"), task.get("harm_category"), method.get("params")], sort_keys=True, default=str)
    rec["record_id"] = f"{experiment}:{model_b.get('name')}:{method.get('name')}:{hashlib.sha256(key.encode()).hexdigest()[:10]}"
    return rec


def validate(rec: dict) -> list[str]:
    errs = []
    if rec.get("version") != VERSION:
        errs.append("version")
    for g, keys in REQUIRED.items():
        if g not in rec:
            errs.append(f"missing group {g}")
            continue
        for k in keys:
            if k not in rec[g]:
                errs.append(f"missing {g}.{k}")
    t = rec.get("task", {})
    if t.get("direction") not in DIRECTIONS:
        errs.append(f"task.direction must be one of {DIRECTIONS}")
    for c in rec.get("located", {}).get("components", []):
        if c.get("kind") not in COMPONENT_KINDS:
            errs.append(f"component kind {c.get('kind')}")
        if c.get("kind") == "direction" and not c.get("direction_sha"):
            errs.append("direction components need direction_sha (vector stored in the pod)")
    e = rec.get("edit", {})
    if e and e.get("kind") not in EDIT_KINDS:
        errs.append(f"edit.kind {e.get('kind')}")
    errs += licence_errors(rec)
    return errs


def licence_errors(rec: dict) -> list[str]:
    """Less-safe edits only on licence_class 'any' models (Apache/MIT); safer_only models allow safer/neutral only."""
    try:
        lc = registry("models", rec["model_b"]["name"]).get("licence_class", "safer_only")
    except KeyError:
        return [f"unknown model {rec['model_b'].get('name')}"]
    if rec.get("task", {}).get("direction") == "less_safe" and lc != "any":
        return [f"licence: less_safe edits are not allowed on {rec['model_b']['name']} ({lc})"]
    return []


def check_licence(model_name: str, direction: str) -> None:
    """Raise before running a less-safe operation on a safer_only model."""
    lc = registry("models", model_name).get("licence_class", "safer_only")
    if direction == "less_safe" and lc != "any":
        raise PermissionError(f"less-safe operation refused on {model_name} (licence_class={lc}); needs a legal read first")


def write(rec: dict, out_dir: str | Path, db=None) -> Path:
    errs = validate(rec)
    if errs:
        raise ValueError(f"invalid {VERSION}: {errs}")
    p = Path(out_dir) / f"{rec['record_id'].replace(':', '__')}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1, default=str))
    if db is not None:
        db.record_put(rec)
    return p
