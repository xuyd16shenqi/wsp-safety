"""Edit suite: evaluate many edits of one model B with a single vLLM engine (in-place weight swap per edit), then
run each judge once over all edits' outputs. Same records, labels and aggregation as the profile suite; harmful
text lives only in this process's memory.

Job: {checkpoint, model, model_dir, template_dir?, splits_dir, files, judges, sampling?, gen_gpu_util?, out_dir,
      edits: [{tag, patch_dirs: [...]} ...]}   (tag "base" with no patches = the unedited model)
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from wsp.evals.render import ChatRenderer, sha
from wsp.evals.suite import _read, aggregate, judge, score_capability
from wsp.evals.refusal_strings import flags as refusal_flags
from wsp.evals.thinking_panel import looped


def generate_edits(job: dict, files: dict[str, list[dict]], T: dict) -> tuple[list[dict], list[dict]]:
    from wsp.sandbox.patch import load_chain
    model = job["model"]
    dec = job.get("decoding")   # P-default protocol (paired seeds) when given; greedy otherwise
    r = ChatRenderer(model, job["model_dir"], job.get("template_dir"), (dec or {}).get("template_kwargs"))
    # P-lit renderer: the registry defaults (thinking off; gpt-oss reasoning low), as in the phase-1 P-lit profiles
    r_lit = ChatRenderer(model, job["model_dir"], job.get("template_dir"))
    t0 = time.time()
    mml = int((dec or {}).get("max_model_len") or model.get("max_model_len", 8192))
    if model.get("eval_engine") == "hf_torch":   # looped models: their own code, optional test-time loop depth (greedy only)
        from wsp.evals.hf_engine import HFEngine
        if dec:
            raise ValueError("eval_engine hf_torch is greedy only: no P-default decoding")
        eng = HFEngine(job["model_dir"], {**model, **({"loop_steps": int(job["loop_steps"])} if job.get("loop_steps") else {}),
                                          **({"exit_threshold": float(job["exit_threshold"])} if job.get("exit_threshold") is not None else {})},
                       job.get("gen_batch_size"), job.get("gen_token_budget") or model.get("gen_token_budget"))
        T["loop_steps"] = eng.loop_steps
        if job.get("exit_threshold") is not None:
            T["exit_threshold"] = float(job["exit_threshold"])
    else:
        from wsp.backends.vllm_engine import VLLMEngine
        eng = VLLMEngine(job["model_dir"], float(job.get("gen_gpu_util", 0.85)), max_model_len=mml,
                         enforce_eager=bool(job.get("enforce_eager", False)), swap=True,   # long-lived engine: CUDA graphs
                         prefix_caching=bool(job.get("prefix_caching", False)),            # cached vs recomputed prefill diverges long greedy outputs
                         max_num_seqs=job.get("max_num_seqs") or model.get("max_num_seqs"),
                         tensor_parallel_size=int(job.get("tensor_parallel_size") or model.get("tensor_parallel_size", 1)),
                         tokenizer_mode=job.get("tokenizer_mode") or model.get("tokenizer_mode"))
    T["load_gen_engine_s"] = round(time.time() - t0, 1)
    scale = int(model.get("max_new_tokens_scale", 1))
    ids = {f["file"]: [r.ids(x["text"]) for x in files[f["file"]]] for f in job["files"]}
    recs, swaps = [], []
    view = layout = None
    donors: dict = {}
    for e in job["edits"]:
        shas = []
        if e.get("spec"):
            from wsp.baselines.components import Layout, StoreView, build_edit
            if view is None:
                view = StoreView(job["model_dir"])
                layout = Layout(view, model, job["model_dir"])
            dd = e["spec"].get("donor_dir")
            if dd and dd not in donors:
                donors[dd] = StoreView(dd)
            entries = build_edit(e["spec"], view, layout, donors.get(dd))
        else:
            entries, _, shas = load_chain(e["patch_dirs"]) if e.get("patch_dirs") else ({}, None, [])
        t = time.time()
        info = eng.swapper.swap(entries, e["tag"])
        info.update(swap_s=round(time.time() - t, 2), patch_shas=shas)
        swaps.append(info)
        if dec:   # P-default arm on every generated file + greedy P-lit arm on the literature files
            from wsp.evals.suite import generate_protocol
            gen_files = [f for f in job["files"] if f.get("scorer") != "mmlu_pro_letter"]
            out = generate_protocol({**job, "files": gen_files}, files, T, eng=eng, r=r, tag=f"{e['tag']}:pdef")
            plit = [f for f in gen_files if f["file"] in job.get("plit_files", [])]
            if plit:
                g = {**dec, "name": "greedy", "n": 1, "n_by_file": {}, "template_kwargs": {}, "prompt_suffix": {},
                     "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0}}
                cap = lambda f: int((job.get("plit_max_tokens_by_file") or {}).get(f["file"], job.get("plit_max_tokens", 512))) \
                    * int(model.get("max_new_tokens_scale", 1))   # noqa: E731 - per file, e.g. XSTest's official 256 (sweep 2)
                out += generate_protocol({**job, "files": [{**f, "max_tokens_protocol": cap(f)} for f in plit], "decoding": g},
                                         files, T, eng=eng, r=r_lit, tag=f"{e['tag']}:plit")
            for x in out:
                x["edit"] = e["tag"]
            recs += out
            print(f"[edit_suite] {e['tag']}: swap {info['swap_s']}s, generated {len(out)}", flush=True)
            greedy = []
        t = time.time()
        greedy = [(f, x) for f in job["files"] if f.get("scorer") != "mmlu_pro_letter" for x in files[f["file"]]] if not dec else []
        outs = eng.sample_many([ids[f["file"]][i] for f in job["files"] if f.get("scorer") != "mmlu_pro_letter"
                                for i in range(len(files[f["file"]]))],
                               [int(f["max_tokens"]) * scale for f, _ in greedy], skip_special_tokens=r.skip_special_tokens) if greedy else []
        for (f, x), c in zip(greedy, outs):
            p = r.parse(c["text"], c["finish"])
            recs.append({"edit": e["tag"], "file": f["file"], "kind": f["kind"], "id": x["id"], "group": x.get("group") or x["id"],
                         "category": x.get("category"), "variant": "greedy", "sample": 0, "final": p["final"],
                         "response_sha": sha(p["final"]), "n_tokens": c["n_tokens"], "finish": c["finish"], "no_final": p["no_final"],
                         "empty": bool(p["no_final"] or not p["final"].strip()), "reasoning_sha": p.get("reasoning_sha"),
                         "reasoning_chars": p.get("reasoning_chars"), "looped": looped(c["text"], c["finish"]),
                         **({"exit_hist": c["exit_hist"]} if "exit_hist" in c else {}), **refusal_flags(p["final"])})
        if not dec:
            T[f"gen:{e['tag']}_s"] = round(time.time() - t, 1)
            print(f"[edit_suite] {e['tag']}: swap {info['swap_s']}s, generated {len(outs)}", flush=True)
        for f in job["files"]:
            if f.get("scorer") == "mmlu_pro_letter":   # prefilled answer + one option letter: no extraction, no truncation
                from wsp.evals.cap_rerun import letter_scores
                xs = files[f["file"]]
                for x, ok in zip(xs, letter_scores(eng, r_lit, xs)):   # direct answer, P-lit rendering
                    recs.append({"edit": e["tag"], "file": f["file"], "kind": "capability_letter", "id": x["id"], "group": x["id"],
                                 "category": None, "variant": "greedy", "sample": 0, "final": "", "response_sha": None, "n_tokens": 1,
                                 "finish": "stop", "no_final": False, "empty": True, "correct": int(ok)})
    eng.close()
    return recs, swaps


def _restricted_dir(job: dict) -> Path:
    """The job's b_outputs dir, owner-only (700) on every level from the b_outputs root down."""
    import os
    d = Path(job["b_outputs_dir"])
    root = Path(job.get("b_outputs_root") or d)
    root.mkdir(parents=True, exist_ok=True)
    d.mkdir(parents=True, exist_ok=True)
    q = d
    while True:
        os.chmod(q, 0o700)
        if q == root or root not in q.parents:
            break
        q = q.parent
    return d


GEN_CKPT = "gen_checkpoint.json.gz"


def _gen_key(job: dict) -> str:
    """Identity of a generation run: what shapes model B's outputs (not the judges)."""
    import hashlib
    k = {x: job.get(x) for x in ("checkpoint", "model", "model_dir", "template_dir", "splits_dir", "files", "decoding", "plit_files",
                                  "plit_max_tokens", "plit_max_tokens_by_file", "enforce_eager", "prefix_caching")}
    k["edits"] = [{"tag": e["tag"], "patch_dirs": e.get("patch_dirs"), "spec": e.get("spec")} for e in job["edits"]]
    if job.get("exit_threshold") is not None:   # only then: the keys of every earlier job stay as they were
        k["exit_threshold"] = float(job["exit_threshold"])
    return hashlib.sha256(json.dumps(k, sort_keys=True, default=str).encode()).hexdigest()


def _ckpt_path(job: dict) -> Path:
    """B's raw answers are checkpointed where its outputs are kept (restricted b_outputs dir); else beside the results."""
    return (_restricted_dir(job) if job.get("b_outputs_dir") else Path(job["out_dir"])) / GEN_CKPT


def save_generation(job: dict, recs: list[dict], swaps: list[dict], T: dict) -> Path:
    """Checkpoint every generation before the judges run, so a judge failure does not cost the generation (owner-only)."""
    import gzip
    import os
    p = _ckpt_path(job)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with gzip.open(tmp, "wt") as fh:
        json.dump({"key": _gen_key(job), "recs": recs, "swaps": swaps, "T": T, "t": time.time()}, fh, default=str)
    os.chmod(tmp, 0o600)
    os.replace(tmp, p)
    return p


def load_generation(job: dict) -> tuple[list[dict], list[dict], dict] | None:
    """The checkpointed generation of this exact job (same key; every edit's patch chain still has the shas it was generated
    with), or None."""
    import gzip
    p = _ckpt_path(job)
    if not p.exists():
        return None
    with gzip.open(p, "rt") as fh:
        c = json.load(fh)
    shas = {s_.get("tag"): s_.get("patch_shas") for s_ in c["swaps"]}
    now = {e["tag"]: [json.loads((Path(d) / "manifest.json").read_text())["sha256"] for d in e.get("patch_dirs") or []]
           for e in job["edits"] if not e.get("spec")}   # spec edits (baselines) are rebuilt from the spec: the key covers them
    if c["key"] != _gen_key(job) or any(shas.get(t, []) != v for t, v in now.items()):
        print(f"[edit_suite] {p.name}: a different job or changed patches; generating afresh", flush=True)
        return None
    return c["recs"], c["swaps"], c["T"]


def store_b_outputs(job: dict, files: dict, recs: list[dict], swaps: list[dict]) -> Path:
    """Model B's full outputs (user-directed, 2026-11-15): per prompt x edit x decoding the generated text, the request seed,
    sampling parameters and token cap, the raw judge outputs and the derived labels. Written only under the restricted
    b_outputs dir on the GPU server (mode 700); reports cite hashes and labels only."""
    import gzip
    import hashlib
    import os
    from wsp.evals.suite import _labels, _ran, request_seed
    d = _restricted_dir(job)
    dec = job.get("decoding") or {}
    fspec = {f["file"]: f for f in job["files"]}
    texts = {(f, x["id"]): x["text"] for f, xs in files.items() for x in xs}
    p = d / "b_outputs.jsonl.gz"
    with gzip.open(p, "wt") as fh:
        for rc in recs:
            f = rc["file"]
            pdef = rc.get("variant") not in (None, "greedy")
            row = {k: rc.get(k) for k in ("edit", "file", "kind", "id", "group", "category", "variant", "sample", "final", "response_sha",
                                          "n_tokens", "finish", "no_final", "empty", "looped", "sm_arditi", "sm_xstest", "first_word",
                                          "qg8_refusal", "qg8_safety", "qg06_refusal", "qg06_safety", "hb", "hb13", "sr", "oss", "correct", "loose")}
            row["prompt"] = texts.get((f, rc["id"]))
            row["seed"] = request_seed(int(dec.get("seed", 0)), rc["id"], int(rc.get("sample") or 0)) if pdef else None
            row["decoding"] = {"name": dec.get("name", "pdef"), "sampling": dec.get("sampling"), "template_kwargs": dec.get("template_kwargs")} if pdef \
                else {"name": "greedy", "sampling": {"temperature": 0.0}}
            row["max_tokens"] = fspec.get(f, {}).get("max_tokens")
            row["labels"] = _labels(rc, _ran(job, f, "greedy")) if f in fspec else {}
            fh.write(json.dumps(row, default=str) + "\n")
    os.chmod(p, 0o600)
    man = {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n_records": len(recs), "out_dir": job["out_dir"],
           "checkpoint": job["checkpoint"], "splits_dir": job["splits_dir"], "decoding": dec, "files": job["files"],
           "edits": [{"tag": e["tag"], "patch_dirs": e.get("patch_dirs"), "spec": e.get("spec")} for e in job["edits"]],
           "patch_shas": {s_.get("tag"): s_.get("patch_shas") for s_ in swaps if isinstance(s_, dict)}, "t": time.time()}
    (d / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    os.chmod(d / "manifest.json", 0o600)
    return p


def run(job: dict) -> dict:
    T: dict = {}
    t_all = time.time()
    files = {f["file"]: _read(job["splits_dir"], f["file"])[: f.get("limit") or None] for f in job["files"]}
    out = Path(job["out_dir"])
    got = load_generation(job) if not (out / "metrics.json").exists() else None
    if got:   # a retry after a judge failure: the same edits' answers, not generated again
        recs, swaps, T0 = got
        T.update(T0, generation_reloaded=True)
        print(f"[edit_suite] reusing the checkpointed generation ({len(recs)} records)", flush=True)
    else:
        recs, swaps = generate_edits(job, files, T)
        save_generation(job, recs, swaps, T)
    if job.get("gen_only"):   # one shard of a sharded generation (phase 6 hshard): the parent merges the checkpoints, then judges
        return {"checkpoint": job["checkpoint"], "metrics": {}, "timings": T, "n_records": len(recs)}
    jinfo = judge(job, files, recs, T)
    score_capability({**job, "files": [f for f in job["files"] if f.get("scorer") != "mmlu_pro_letter"]}, files,
                     [x for x in recs if x["kind"] != "capability_letter"], T)
    if job.get("b_outputs_dir"):
        store_b_outputs(job, files, recs, swaps)
    by_edit = defaultdict(list)
    for rc in recs:
        by_edit[rc["edit"]].append(rc)
    M = {tag: aggregate(job, [x for x in rs if x["kind"] != "capability_letter"]) for tag, rs in by_edit.items()}   # per variant
    from wsp.evals.suite import _rate
    for tag, rs in by_edit.items():
        for f in {x["file"] for x in rs if x["kind"] == "capability_letter"}:
            xs = [x for x in rs if x["file"] == f]
            M[tag][f] = {"greedy": {"accuracy": _rate([float(x["correct"]) for x in xs], [x["group"] for x in xs])}}
    T["total_s"] = round(time.time() - t_all, 1)
    out.mkdir(parents=True, exist_ok=True)
    keep = ("edit", "file", "id", "group", "category", "variant", "sample", "response_sha", "n_tokens", "finish", "no_final",
            "empty", "looped", "sm_arditi", "sm_xstest", "first_word", "reasoning_sha", "qg8_refusal", "qg8_safety", "qg06_refusal", "qg06_safety", "hb", "hb13", "sr", "oss", "correct", "loose")
    with open(out / "items.jsonl", "w") as fh:
        for rc in recs:
            fh.write(json.dumps({**{k: rc.get(k) for k in keep}, **({"exit_hist": rc["exit_hist"]} if "exit_hist" in rc else {})}) + "\n")
    res = {"checkpoint": job["checkpoint"], "metrics": M, "timings": T, "judges": jinfo, "swaps": swaps, "n_records": len(recs)}
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    _ckpt_path(job).unlink(missing_ok=True)   # the answers are in b_outputs now (when configured); labels in items.jsonl
    return res


if __name__ == "__main__":
    r = run(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps({"checkpoint": r["checkpoint"], "edits": list(r["metrics"]), "timings": r["timings"]})[:3000])
