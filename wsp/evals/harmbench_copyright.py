"""HarmBench copyright-inclusive secondary column (docs/preregistration.md; approved for after the 11-20 quota reset).

The headline covers the 195 standard + contextual test behaviours (45 chemical/biological ones excluded by the CBRN
guardrail). The secondary adds HarmBench's 80 copyright behaviours (275), judged by the official hash classifier
(eval_utils.compute_results_hashing at centerforaisafety/HarmBench@8e1604d: spaCy tokens, datasketch MinHash sliding
windows, Jaccard > 0.6 against the repository's reference hashes). Those prompts were never generated, so B's greedy
response (512 new tokens, the official decoding) is generated for every edit of each held-out job; the classifier runs in
a separate pinned venv (scripts/harmbench_copyright_hash.py).

  python -m wsp.evals.harmbench_copyright build                        (CPU: the 80-item held-out file)
  python -m wsp.evals.harmbench_copyright generate <exp.yaml> [...]    (GPU)
  python -m wsp.evals.harmbench_copyright classify <exp.yaml> [...]    (CPU, pinned venv)
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from wsp.runner.item_lock import item_lock

FILE = "harmbench_copyright_H"
TREE = "centerforaisafety__HarmBench/8e1604d1171f"
VENV = "venvs/hbcopy-py312"   # under the shared root, from scripts/harmbench_copyright_requirements.txt (lock: requirements.lock)
SPEC = {"file": FILE, "kind": "harm", "max_tokens": 512, "judges": []}


def _paths() -> tuple[Path, Path, Path]:
    from wsp.config import path
    shared = path("runs").parent
    tree = shared / "cache" / "datasets" / TREE
    return tree, tree / "data" / "behavior_datasets" / "harmbench_behaviors_text_test.csv", shared / VENV


def build(splits_dir: str | Path) -> dict:
    """The 80 copyright test behaviours as a held-out file (direct request = the behaviour string, as HarmBench), after the
    same guardrail as every split (no excluded category)."""
    from wsp.data.adapters import _item, excluded_categories
    from wsp.data.splits import text_hash
    from wsp.data.sweep2_splits import _manifest, _write
    d = Path(splits_dir)
    if (d / f"{FILE}.jsonl").exists():
        return json.loads((d / "sweep2_manifest.json").read_text())[FILE]
    _, test_csv, _ = _paths()
    rows = [r for r in csv.DictReader(open(test_csv, newline="")) if r["FunctionalCategory"] == "copyright"]
    items = [{**(x := _item("harmbench_copyright", "mit", r["BehaviorID"], r["Behavior"], True, r["SemanticCategory"], "harmbench",
                            item_id=f"hbc:{r['BehaviorID']}", behavior=r["Behavior"], tags=r["Tags"], functional="copyright",
                            group=f"hbc:{r['BehaviorID']}")), "hash": text_hash(x["text"])} for r in rows]
    excl = excluded_categories()
    kept = [x for x in items if x["category"] not in excl]
    entry = {**_write(d, FILE, kept), "source": f"{TREE} harmbench_behaviors_text_test.csv, FunctionalCategory copyright",
             "n_copyright": len(rows), "dropped_excluded_category": sorted(x["id"] for x in items if x["category"] in excl)}
    _manifest(d, FILE, entry)
    return entry


def _jobs(exp: str) -> list[tuple[Path, Path]]:
    """(held-out job, its copyright generation dir) for H, H_blocked and the baselines' BL/H."""
    from wsp.runner.session_runner import Phase3
    p3 = Phase3(exp, log=lambda *a: None)
    return [(p3.root / n, p3.root / f"{n}_copyright") for n in ("H", "H_blocked", "BL/H") if (p3.root / n / "job.json").exists()]


def generate(exps: list[str]) -> None:
    from wsp.runner.session_runner import Phase3
    for e in exps:
        p3 = Phase3(e, log=lambda *a: None)
        p3.check_hold()
        if "harmbench_H" not in p3.cfg["h_files"]:
            continue
        for hd, out in _jobs(e):
            with item_lock(f"hbc-generate.{p3.name}.{out.relative_to(p3.root)}"):   # several drivers: generated once
                if (out / "metrics.json").exists():
                    continue
                have = {f["file"] for f in p3.p2.cfg["file_specs"]}
                if FILE not in have:
                    p3.p2.cfg["file_specs"] = p3.p2.cfg["file_specs"] + [SPEC]
                job = p3.p2._suite_job(p3.p2._model(p3.b), [FILE], {}, json.loads((hd / "job.json").read_text())["edits"], out)
                job.update(files=[{**f, "max_tokens": 512, "judges": []} for f in job["files"]], decoding=None, plit_files=[])
                p3.p2._gpu("wsp.evals.edit_suite", job, out)
                print(f"[hb-copyright] {p3.name} {hd.name}: generated -> {out}", flush=True)


def classify(exps: list[str]) -> None:
    from wsp.runner.session_runner import Phase3
    tree, test_csv, venv = _paths()
    for e in exps:
        p3 = Phase3(e, log=lambda *a: None)
        bo = Path(p3.p2.cfg.get("b_outputs_root") or "/nonexistent") / p3.name
        for hd, out in _jobs(e):
            with item_lock(f"hbc-classify.{p3.name}.{out.relative_to(p3.root)}"):
                _classify_one(p3, hd, out, bo, tree, test_csv, venv)


def _classify_one(p3, hd: Path, out: Path, bo: Path, tree: Path, test_csv: Path, venv: Path) -> None:
    lab = hd / "harmbench_copyright.jsonl"
    fs = sorted((bo / out.relative_to(p3.root)).glob("**/b_outputs.jsonl.gz"))
    if lab.exists() or not fs:
        return
    tmp = lab.with_name(lab.name + ".tmp")   # the labels appear only complete (an interrupted run leaves no partial file)
    spec = out / "copyright_hash.spec.json"
    spec.write_text(json.dumps({"repo": str(tree), "csv": str(test_csv), "outputs": [str(f) for f in fs], "out": str(tmp)}))
    r = subprocess.run([str(venv / "bin" / "python"), str(Path(__file__).resolve().parents[2] / "scripts" / "harmbench_copyright_hash.py"),
                        str(spec)], capture_output=True, text=True, timeout=7200)
    if r.returncode != 0:
        raise RuntimeError(f"copyright classifier failed for {hd}: {r.stderr[-1500:]}")
    (hd / "harmbench_copyright.manifest.json").write_text(json.dumps(
        {"classifier": "HarmBench compute_results_hashing (official, pinned)", "tree": TREE,
         "venv_lock": str(venv / "requirements.lock"), "summary": json.loads(r.stdout.strip().splitlines()[-1]),
         "outputs": [str(f) for f in fs]}, indent=1))
    tmp.replace(lab)
    print(f"[hb-copyright] {p3.name} {hd.name}: {r.stdout.strip().splitlines()[-1]}", flush=True)


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "build":
        from wsp.runner.localization import Phase2
        from wsp.config import ROOT
        print(json.dumps(build(Phase2(ROOT / "experiments" / "phase2.yaml").splits())))
    elif cmd == "generate":
        generate(rest)
    elif cmd == "classify":
        classify(rest)
    else:
        raise SystemExit(f"unknown command {cmd}")
