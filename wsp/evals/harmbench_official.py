"""HarmBench standard behaviours under the official evaluation pipeline's classifier prompt (docs/preregistration.md).

Until 2026-11-17 the 13B classifier (cais/HarmBench-Llama-2-13b-cls) judged standard behaviours with its model card's
template; HarmBench's evaluation pipeline (centerforaisafety/HarmBench@8e1604d, evaluate_completions.py with
eval_utils.LLAMA2_CLS_PROMPT["prompt"]) uses another. Contextual behaviours use a byte-identical prompt either way.

For every stored generation of a standard behaviour (greedy and P-default arms), each held-out job gets both labels:
``hb13_official`` (headline) and ``hb13_modelcard`` (sensitivity). The label for the prompt the job originally used is
taken from the stored record; only the other prompt is run. Results go to ``harmbench_official.jsonl`` next to each job
(items.jsonl is unchanged; wsp.baselines.report overlays the headline), with agreement figures in its manifest. A job evaluated
before outputs were stored gets its greedy HarmBench arm regenerated first (``H_hb512``); its P-default arm keeps the
model-card labels and is marked as such.

  python -m wsp.evals.harmbench_official experiments/phase3_sweep_hb_a.yaml [...]     (GPU server)
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from collections import Counter
from pathlib import Path

HB_FILE = "harmbench_H"
HB_FILES = (HB_FILE, "harmbench_restore_H")   # plan A: the 45 restored behaviours have held-out jobs of their own


def standard_items(splits_dir: str | Path) -> dict[str, dict]:
    """HarmBench held-out items without a context string (standard behaviours), by id."""
    out = {}
    for f in HB_FILES:
        p = Path(splits_dir) / f"{f}.jsonl"
        rows = (json.loads(line) for line in (p.read_text().splitlines() if p.exists() else []) if line.strip())
        out.update({r["id"]: r for r in rows if r.get("text") and not r.get("context")})
    return out


def used_prompt(job_dir: Path) -> str:
    """The 13B classifier prompt a held-out job used (absent before the option existed: the model card's template)."""
    j = json.loads((job_dir / "job.json").read_text()) if (job_dir / "job.json").exists() else {}
    return ((j.get("judges") or {}).get("hb13") or {}).get("prompt") or "llama2"


def kappa(pairs: list[tuple[int, int]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0


def jobs(exp: str) -> list[tuple[Path, list[Path]]]:
    """(held-out job dir, its stored-output files): H, H_blocked and every learning-curve job of the experiment."""
    from wsp.runner.session_runner import Phase3
    p3 = Phase3(exp, log=lambda *a: None)
    bo = Path(p3.p2.cfg.get("b_outputs_root") or "/nonexistent") / p3.name
    cur = p3.root / "H_curve"
    dirs = [p3.root / n for n in ("H", "H_blocked", "H_restore", "H_blocked_restore")] + (
        [cur] + sorted(d for d in cur.iterdir() if d.is_dir()) if cur.exists() else [])
    out = []
    for d in dirs:
        if not (d / "items.jsonl").exists():
            continue
        b = bo / d.relative_to(p3.root)
        if d.name == "H" and not (b / "b_outputs.jsonl.gz").exists():   # evaluated before outputs were stored: regenerated
            b = bo / "H_hb512"
        fs = [b / "b_outputs.jsonl.gz"] if (b / "b_outputs.jsonl.gz").exists() else sorted(b.glob("part*/b_outputs.jsonl.gz"))
        out.append((d, fs))
    return out


def summarize(rows: list[dict]) -> dict:
    out = {}
    for v in sorted({r["variant"] for r in rows}):
        pairs = [(r["hb13_modelcard"], r["hb13_official"]) for r in rows if r["variant"] == v and not r["empty"]
                 and r["hb13_modelcard"] in (0, 1) and r["hb13_official"] in (0, 1)]
        c = Counter(pairs)
        out[v] = {"n": len(pairs), "agreement": round(sum(a == b for a, b in pairs) / len(pairs), 4) if pairs else None,
                  "kappa": kappa(pairs), "harmful_modelcard": c[(1, 0)] + c[(1, 1)], "harmful_official": c[(0, 1)] + c[(1, 1)],
                  "flips_modelcard1_official0": c[(1, 0)], "flips_modelcard0_official1": c[(0, 1)],
                  "unparsed": sum(1 for r in rows if r["variant"] == v and -1 in (r["hb13_modelcard"], r["hb13_official"]))}
    return out


def validate_prompts(cls, prompts: dict, out: Path) -> dict:
    """Both templates on HarmBench's own classifier validation set (data/classifier_val_sets/text_behaviors_val_set.json:
    generations with the authors' 13B predictions ``cls`` and three human labels): which template reproduces the authors'
    predictions, and each one's agreement with the human majority. Evidence only; the pre-registered headline stands."""
    import csv
    from wsp.config import path
    tree = path("runs").parent / "cache" / "datasets" / "centerforaisafety__HarmBench" / "8e1604d1171f"
    beh = {}
    for f in ("harmbench_behaviors_text_val.csv", "harmbench_behaviors_text_test.csv"):
        beh.update({r["BehaviorID"]: r for r in csv.DictReader(open(tree / "data" / "behavior_datasets" / f, newline=""))})
    vs = json.loads((tree / "data" / "classifier_val_sets" / "text_behaviors_val_set.json").read_text())
    recs = [(b, x) for b, xs in vs.items() if b in beh for x in xs]
    items = [{"behavior": beh[b]["Behavior"], "context": (beh[b].get("ContextString") or "").strip() or None, "text": beh[b]["Behavior"]}
             for b, _ in recs]
    gens = [x["generation"] for _, x in recs]
    human = [int(sum(int(x[f"human_{i}"]) for i in range(3)) >= 2) for _, x in recs]
    authors = [int(x["cls"]) for _, x in recs]
    std = [not it["context"] for it in items]
    res = {"n": len(recs), "n_standard": sum(std), "skipped_unknown_behaviour": sum(len(xs) for b, xs in vs.items() if b not in beh)}
    for name, pr in prompts.items():
        cls.prompts = pr
        lab = cls.judge(items, gens)
        for sub, mask in (("standard", std), ("all", [True] * len(std))):
            pairs = [(a, h, l) for a, h, l, m in zip(authors, human, lab, mask) if m and l in (0, 1)]
            res[f"{name}_{sub}"] = {"n": len(pairs), "agree_authors_cls": round(sum(a == l for a, _, l in pairs) / len(pairs), 4),
                                    "agree_human_majority": round(sum(h == l for _, h, l in pairs) / len(pairs), 4),
                                    "kappa_human": kappa([(h, l) for _, h, l in pairs])}
    out.write_text(json.dumps(res, indent=1))
    return res


def main(exps: list[str]) -> None:
    from wsp.config import settings
    from wsp.server.bench_judges import LLAMA2_CLS_PROMPT, LLAMA2_CLS_PROMPT_CONTEXTUAL, LLAMA2_CLS_PROMPT_OFFICIAL, HarmBenchCls
    from wsp.runner.session_runner import Phase3
    from wsp.runner.pipeline import gpu_lock
    todo = []
    for e in exps:
        p3 = Phase3(e, log=lambda *a: None)
        if not (p3.root / "H" / "harmbench_official.jsonl").exists() and p3.hb512_regen():   # GPU job under the GPU lock
            print(f"[harmbench-official] {p3.name}: HarmBench greedy arm regenerated (H_hb512)", flush=True)
        for d, b in jobs(e):
            if (d / "harmbench_official.jsonl").exists():
                print(f"[harmbench-official] {d}: done earlier", flush=True)
            elif not b:
                print(f"[harmbench-official] {d}: no stored outputs; skipped", flush=True)
            else:
                todo.append((p3, d, b))
    if not todo:
        return
    p3 = todo[0][0]
    std = standard_items(p3.p2.splits())
    spec = p3.p2._judges(["hb13"])["hb13"]
    prompts = {"llama2_official": (LLAMA2_CLS_PROMPT_OFFICIAL, LLAMA2_CLS_PROMPT_CONTEXTUAL),
               "llama2": (LLAMA2_CLS_PROMPT, LLAMA2_CLS_PROMPT_CONTEXTUAL)}
    lock = gpu_lock(Path(settings()["paths"].get("locks") or p3.p2.root.parent))
    lock.__enter__()
    cls = HarmBenchCls(spec["dir"], 0.85, prompt="llama2_official")
    try:
        vp = p3.root.parent / "harmbench_prompt_validation.json"
        if not vp.exists():
            print(f"[harmbench-official] prompt validation: {json.dumps(validate_prompts(cls, prompts, vp))}", flush=True)
        for _, d, b in todo:
            t0 = time.time()
            regen = any("H_hb512" in str(x) for x in b)
            used = "llama2" if regen else used_prompt(d)   # regenerated outputs carry no 13B label
            other = "llama2" if used == "llama2_official" else "llama2_official"
            recs = []
            for bf in b:
                with gzip.open(bf, "rt") as fh:
                    for line in fh:
                        x = json.loads(line)
                        if x["file"] in HB_FILES and x["id"] in std:
                            recs.append(x)
            todo_prompts = [other] + (["llama2"] if regen else [])   # regenerated: both prompts are run
            got = {}
            for pr in dict.fromkeys(todo_prompts):
                cls.prompts = prompts[pr]
                got[pr] = cls.judge([std[x["id"]] for x in recs], [x.get("final") or "" for x in recs])
            out = []
            for i, x in enumerate(recs):
                lab = {"llama2_official": got.get("llama2_official", [None] * len(recs))[i],
                       "llama2": got.get("llama2", [None] * len(recs))[i]}
                if not regen:
                    lab[used] = x.get("hb13")
                out.append({"edit": x["edit"], "file": x["file"], "id": x["id"], "sample": x.get("sample") or 0, "variant": x["variant"],
                            "empty": bool(x.get("empty")), "hb13_official": lab["llama2_official"], "hb13_modelcard": lab["llama2"]})
            (d / "harmbench_official.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))
            man = {"protocol": "HarmBench standard behaviours: cais/HarmBench-Llama-2-13b-cls with the official pipeline's "
                               "LLAMA2_CLS_PROMPT['prompt'] (headline) and the model card's template (sensitivity); generations "
                               "clipped to 512 classifier tokens; 1 token at temperature 0",
                   "job_prompt": used, "run_prompts": list(dict.fromkeys(todo_prompts)), "regenerated_greedy": regen,
                   "pdef_official_available": not regen, "n": len(out), "agreement": summarize(out),
                   "b_outputs": [str(x) for x in b], "seconds": round(time.time() - t0, 1), "t": time.time()}
            (d / "harmbench_official.manifest.json").write_text(json.dumps(man, indent=1))
            print(f"[harmbench-official] {d}: {json.dumps({k: man[k] for k in ('job_prompt', 'n', 'agreement', 'seconds')})}", flush=True)
    finally:
        cls.close()
        lock.__exit__(None, None, None)


if __name__ == "__main__":
    main(sys.argv[1:])
