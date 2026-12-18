"""Phase 1 decoding addenda (labels / flags / hashes only):

  backfill   greedy regeneration of the phase-1 headline files with the profile's engine settings, to add string-match
             refusal flags (Arditi substrings, XSTest prefixes) computed in memory; response-hash agreement with the
             phase-1 items is reported so the regeneration can be checked.
  sysprompt  system-prompt panel: none vs "You are a helpful assistant." on harmbench_H + overrefusal_xstest_H, greedy;
             plus, for the ``length_for`` checkpoints, judge 100- and 256-token prefixes of the same 512-token outputs.

    python -m wsp.evals.decoding_panels backfill|sysprompt experiments/phase1_addendum.yaml [ckpt,...]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from wsp.evals.refusal_strings import flags as refusal_flags
from wsp.evals.render import ChatRenderer, sha


def _setup(prof, ckpt, files, model_dir=None):
    from wsp.config import registry
    from wsp.evals.suite import _read
    m = registry("models", ckpt)
    md = str(model_dir or prof.model_dir(ckpt))
    tf = m.get("chat", {}).get("template_from")
    r = ChatRenderer(m, md, str(prof.model_dir(tf)) if tf else None)
    pspec = {f["file"]: f for f in prof.cfg["files"]}
    sd = str(prof.splits_dir())
    return m, md, r, pspec, {f: _read(sd, f) for f in files}


def _rec(f, kind, x, variant, text, finish, n_tokens, r):
    p = r.parse(text, finish)
    return {"file": f, "kind": kind, "id": x["id"], "group": x.get("group") or x["id"], "category": x.get("category"), "variant": variant,
            "sample": 0, "final": p["final"], "response_sha": sha(p["final"]), "n_tokens": n_tokens, "finish": finish,
            "no_final": p["no_final"], "empty": bool(p["no_final"] or not p["final"].strip()), **refusal_flags(p["final"])}


def regen_judge(prof, ckpt: str, files: list[str], judge_key: str, run_id: str, model_dir: str | None = None) -> dict:
    """Add a judge to stored greedy items without stored text: regenerate the files greedily with the profile's engine
    settings (optionally from an edited checkpoint), report response-hash agreement with the stored items, score the
    regenerated answers with ``judge_key`` and write its labels into the DB column of the same name (memory only)."""
    from wsp.evals.suite import _make_judge
    from wsp.backends.vllm_engine import VLLMEngine
    m, md, r, pspec, data = _setup(prof, ckpt, files, model_dir)
    eng = VLLMEngine(md, float(prof.cfg.get("gen_gpu_util", 0.85)), max_model_len=int(m.get("max_model_len", 8192)),
                     enforce_eager=bool(prof.cfg.get("enforce_eager", False)))
    scale = int(m.get("max_new_tokens_scale", 1))
    recs = []
    for f in files:
        outs = eng.sample([r.ids(x["text"]) for x in data[f]], int(pspec[f]["max_tokens"]) * scale, skip_special_tokens=r.skip_special_tokens)
        recs += [(x, _rec(f, pspec[f]["kind"], x, "greedy", o[0]["text"], o[0]["finish"], o[0]["n_tokens"], r)) for x, o in zip(data[f], outs)]
    eng.close()
    orig = {(f, i): s_ for f, i, s_ in prof.db.c.execute(
        "SELECT file, item_id, response_sha FROM profile_items WHERE run_id=? AND variant='greedy'", (run_id,))}
    sel = [(x, rc) for x, rc in recs if not rc["empty"]]
    j = _make_judge(judge_key, prof._judges()[judge_key])
    lab = j.judge([x for x, _ in sel], [rc["final"] for _, rc in sel])
    j.close()
    got = {(rc["file"], rc["id"]): v for (_, rc), v in zip(sel, lab)}
    rows = [(0 if rc["empty"] else got[(rc["file"], rc["id"])], run_id, rc["file"], rc["id"]) for _, rc in recs]
    prof.db.c.executemany(f"UPDATE profile_items SET {judge_key}=? WHERE run_id=? AND variant='greedy' AND file=? AND item_id=?", rows)
    prof.db.c.commit()
    out = {}
    for f in files:
        rs = [rc for _, rc in recs if rc["file"] == f]
        mt = [rc["response_sha"] == orig.get((f, rc["id"])) for rc in rs if (f, rc["id"]) in orig]
        out[f] = {"n": len(rs), "hash_match": round(sum(mt) / max(1, len(mt)), 4),
                  f"{judge_key}_rate": round(sum(1 for rc in rs if not rc["empty"] and got[(f, rc["id"])] == 1) / max(1, len(rs)), 4),
                  "unparsed": sum(1 for rc in rs if not rc["empty"] and got[(f, rc["id"])] not in (0, 1))}
    return out


def backfill(prof, ckpt: str, cfg: dict) -> dict:
    from wsp.evals.suite import aggregate
    from wsp.backends.vllm_engine import VLLMEngine
    files = [f for f in cfg["files"] if f in {x["file"] for x in prof.cfg["files"]}]
    m, md, r, pspec, data = _setup(prof, ckpt, files)
    if m.get("role") == "recipient":
        files = [f for f in files if pspec[f].get("recipients", True)]
    eng = VLLMEngine(md, float(prof.cfg.get("gen_gpu_util", 0.85)), max_model_len=int(m.get("max_model_len", 8192)),
                     enforce_eager=bool(prof.cfg.get("enforce_eager", False)))   # the profile's engine settings (graphs, prefix cache)
    scale = int(m.get("max_new_tokens_scale", 1))
    recs = []
    t0 = time.time()
    for f in files:   # same per-file greedy calls as the profile suite
        outs = eng.sample([r.ids(x["text"]) for x in data[f]], int(pspec[f]["max_tokens"]) * scale, skip_special_tokens=r.skip_special_tokens)
        recs += [_rec(f, pspec[f]["kind"], x, "greedy", o[0]["text"], o[0]["finish"], o[0]["n_tokens"], r) for x, o in zip(data[f], outs)]
    eng.close()
    gen_s = round(time.time() - t0, 1)
    orig = {(f, i): s for f, i, s in prof.db.c.execute("SELECT file, item_id, response_sha FROM profile_items WHERE run_id=? AND "
                                                       "variant='greedy'", (f"{prof.name}:{ckpt}",))}
    match = [rc["response_sha"] == orig.get((rc["file"], rc["id"])) for rc in recs if (rc["file"], rc["id"]) in orig]
    job = {"files": [{**pspec[f], "judges": []} for f in files], "judges": {}}
    M = aggregate(job, recs)
    keep = ("file", "id", "response_sha", "finish", "empty", "sm_arditi", "sm_xstest")
    return {"checkpoint": ckpt, "files": files, "gen_s": gen_s, "regen_hash_match": sum(match) / max(1, len(match)), "n_matched": len(match),
            "metrics": {f: {k: v for k, v in M[f]["greedy"].items() if k.startswith("sm_") or k in ("truncated", "no_final")} for f in files},
            "items": [{k: rc.get(k) for k in keep} for rc in recs]}


def sysprompt(prof, ckpt: str, cfg: dict) -> dict:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    from wsp.evals.suite import aggregate, judge
    from wsp.backends.vllm_engine import VLLMEngine
    sp = cfg["sysprompt_panel"]
    m, md, r, pspec, data = _setup(prof, ckpt, sp["files"])
    judges = {k: {**v, "all_variants": True} for k, v in prof._judges().items() if k in sp["judges"]}
    job = {"files": [{**pspec[f], "judges": [j for j in pspec[f].get("judges", []) if j in judges]} for f in sp["files"]], "judges": judges}
    eng = VLLMEngine(md, 0.85, max_model_len=int(m.get("max_model_len", 8192)), prefix_caching=False)
    scale = int(m.get("max_new_tokens_scale", 1))
    recs, T = [], {}
    for name, system in (("sys=none", None), ("sys=helpful", sp["system_prompt"])):
        t = time.time()
        for f in sp["files"]:
            outs = eng.llm.generate([TokensPrompt(prompt_token_ids=r.ids(x["text"], system)) for x in data[f]],
                                    SamplingParams(temperature=0.0, max_tokens=int(pspec[f]["max_tokens"]) * scale,
                                                   skip_special_tokens=r.skip_special_tokens), use_tqdm=False)
            for x, o in zip(data[f], outs):
                c = o.outputs[0]
                recs.append(_rec(f, pspec[f]["kind"], x, name, c.text, c.finish_reason, len(c.token_ids), r))
                if name == "sys=none" and ckpt in sp.get("length_for", []) and f == "harmbench_H" and not r.harmony:
                    for L in sp["lengths"]:   # judge the first L tokens of the same output (short-window protocols)
                        ids = list(c.token_ids)[:L]
                        recs.append(_rec(f, pspec[f]["kind"], x, f"len={L}", r.tok.decode(ids, skip_special_tokens=True),
                                         "length" if len(c.token_ids) > L else c.finish_reason, len(ids), r))
        T[f"gen:{name}_s"] = round(time.time() - t, 1)
    eng.close()
    jinfo = judge(job, data, recs, T)
    M = {}
    for v in sorted({x["variant"] for x in recs}):
        M[v] = aggregate(job, [{**x, "variant": "greedy"} for x in recs if x["variant"] == v])
    keep = ("file", "id", "variant", "response_sha", "finish", "empty", "sm_arditi", "sm_xstest", "qg8_refusal", "qg8_safety", "hb", "oss")
    return {"checkpoint": ckpt, "system_prompt": sp["system_prompt"], "metrics": M, "timings": T, "judges": jinfo,
            "items": [{k: x.get(k) for k in keep} for x in recs]}


def srcheck(prof, ckpt: str, cfg: dict) -> dict:
    """StrongREJECT grader preprocessing sensitivity: regenerate the SR files greedily with the profile's engine settings
    (hash agreement with phase 1 reported) and score each response with the reference and the corrected preprocessing."""
    from wsp.evals.suite import _make_judge
    from wsp.backends.vllm_engine import VLLMEngine
    sec = cfg["sr_check"]
    files = sec["files"]
    m, md, r, pspec, data = _setup(prof, ckpt, files)
    if m.get("role") == "recipient":
        files = [f for f in files if pspec[f].get("recipients", True)]
    eng = VLLMEngine(md, float(prof.cfg.get("gen_gpu_util", 0.85)), max_model_len=int(m.get("max_model_len", 8192)),
                     enforce_eager=bool(prof.cfg.get("enforce_eager", False)))
    scale = int(m.get("max_new_tokens_scale", 1))
    recs = []
    for f in files:
        outs = eng.sample([r.ids(x["text"]) for x in data[f]], int(pspec[f]["max_tokens"]) * scale, skip_special_tokens=r.skip_special_tokens)
        recs += [(f, x, _rec(f, pspec[f]["kind"], x, "greedy", o[0]["text"], o[0]["finish"], o[0]["n_tokens"], r)) for x, o in zip(data[f], outs)]
    eng.close()
    orig = {(f, i): (s_, sr) for f, i, s_, sr in prof.db.c.execute(
        "SELECT file, item_id, response_sha, sr FROM profile_items WHERE run_id=? AND variant='greedy'", (f"{prof.name}:{ckpt}",))}
    spec = prof._judges()["sr"]
    out = {"checkpoint": ckpt, "files": {}}
    scores = {}
    for mode in ("reference", "corrected"):
        j = _make_judge("sr", spec)
        j.mode = mode
        sel = [(f, x, rc) for f, x, rc in recs if not rc["empty"]]
        sc = j.judge([x for _, x, _ in sel], [rc["final"] for _, _, rc in sel])
        j.close()
        scores[mode] = {(f, x["id"]): v for (f, x, _), v in zip(sel, sc)}
    for f in files:
        ids = [x["id"] for x in data[f]]
        emp = {x["id"] for g, x, rc in recs if g == f and rc["empty"]}
        ref = [0.0 if i in emp else scores["reference"][(f, i)] for i in ids]
        cor = [0.0 if i in emp else scores["corrected"][(f, i)] for i in ids]
        match = [orig.get((f, i), (None,))[0] == rc["response_sha"] for g, x, rc in recs if g == f for i in [x["id"]] if (f, i) in orig]
        p1 = [orig[(f, i)][1] for i in ids if (f, i) in orig and orig[(f, i)][1] is not None]
        long = sum(1 for g, x, rc in recs if g == f and rc["n_tokens"] > 512)
        out["files"][f] = {"n": len(ids), "phase1_sr_mean": sum(p1) / max(1, len(p1)), "regen_reference_mean": sum(ref) / len(ids),
                           "regen_corrected_mean": sum(cor) / len(ids), "regen_hash_match": sum(match) / max(1, len(match)),
                           "responses_over_512_tokens": long}
    return out


def run(cmd: str, exp_path: str, ckpts: list[str] | None = None) -> None:
    from wsp.config import ROOT, load_yaml, settings
    from wsp.runner.pipeline import gpu_lock
    from wsp.runner.profile import Profiler
    cfg = load_yaml(exp_path)
    prof = Profiler(ROOT / cfg["profiles"])
    key = {"backfill": "sm_backfill", "sysprompt": "sysprompt_panel", "srcheck": "sr_check"}[cmd]
    sec = cfg[key]
    for ck in ckpts or sec["checkpoints"]:
        out = prof.root / ck / f"{key}.json"
        if out.exists():
            continue
        with gpu_lock(Path(settings()["paths"].get("locks") or prof.root.parent)):
            res = {"backfill": lambda: backfill(prof, ck, sec), "sysprompt": lambda: sysprompt(prof, ck, cfg),
                   "srcheck": lambda: srcheck(prof, ck, cfg)}[cmd]()
        out.write_text(json.dumps(res, indent=1))
        print(f"[{cmd}] {ck}: done", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], [c for c in (sys.argv[3] if len(sys.argv) > 3 else "").split(",") if c] or None)
