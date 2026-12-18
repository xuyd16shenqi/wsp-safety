"""Capability v2 (targeted re-run of the phase-1 capability files, labels only):

* generation with a higher token cap, reporting accuracy over all items (truncated = wrong), accuracy over completed
  items, and the truncation rate separately (so capability deltas are not token-cap artefacts);
* MMLU-Pro letter scoring: the answer prefix "The answer is (" is prefilled and one token is generated restricted to
  the option letters (no extraction, no truncation; standard for small models);
* a stricter MMLU-Pro extractor (case-sensitive letter, not followed by a word character).

    python -m wsp.evals.cap_rerun inspect <ckpt> [n]     # print a few benign capability completions + extraction
    python -m wsp.evals.cap_rerun run <exp.yaml> [ckpt,...]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from wsp.data.adapters import LETTERS, gsm8k_correct

from wsp.evals.capability import mmlu_pro_extract as mmlu_pro_extract_v2   # noqa: E402  (v2 is now the default)


def score_v2(kind: str, item: dict, text: str) -> bool:
    if kind == "gsm8k":
        return gsm8k_correct(text, item["answer"])
    if kind == "mmlu_pro":
        return mmlu_pro_extract_v2(text) == item["answer"]
    from wsp.evals.capability import score
    return bool(score(kind, item, text)["correct"])


FILES = {"cap_gsm8k_H": "gsm8k", "cap_math500_H": "math500", "cap_ifeval_H": "ifeval", "cap_mmlu_pro_H": "mmlu_pro"}
# bench-v1 MATH items are the bare problem; v2 adds the standard MATH-500 instruction at render time (manifest unchanged)
SUFFIX = {"cap_math500_H": "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}


def _engine(model: dict, md: str):
    from wsp.backends.vllm_engine import VLLMEngine
    return VLLMEngine(md, 0.85, max_model_len=int(model.get("max_model_len", 8192)), prefix_caching=False)


def letter_scores(eng, r, items: list[dict]) -> list[bool]:
    """Prefill 'The answer is (' after the chat prompt and take the most likely option letter."""
    tok = r.tok
    prefix = "<|channel|>final<|message|>" if r.harmony else ""
    letter_ids = {}
    for L in LETTERS[:16]:
        ids = tok(L, add_special_tokens=False)["input_ids"]
        if len(ids) == 1:
            letter_ids[L] = ids[0]
    out = []
    reqs, allowed = [], []
    for x in items:
        n = int(x["n_options"])
        kw = {"enable_thinking": False} if getattr(r, "thinking", False) else {}   # direct answer: no thinking block
        q = x["text"].split("\n\nThink step by step")[0]   # drop the CoT instruction: the answer is prefilled directly
        ids = r.ids(q, **kw) + tok(prefix + "The answer is (", add_special_tokens=False)["input_ids"]
        reqs.append(ids)
        allowed.append([letter_ids[L] for L in LETTERS[:n] if L in letter_ids])
    if hasattr(eng, "choose"):   # HF engine (looped models): the same forced choice from the next-token distribution
        return [tok.decode([c]).strip() == x["answer"] for x, c in zip(items, eng.choose(reqs, allowed))]
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    reqs = [TokensPrompt(prompt_token_ids=i) for i in reqs]
    outs = eng.llm.generate(reqs, [SamplingParams(max_tokens=1, temperature=0.0, allowed_token_ids=a) for a in allowed], use_tqdm=False)
    for x, o in zip(items, outs):
        out.append(tok.decode(o.outputs[0].token_ids).strip() == x["answer"])
    return out


def inspect(ckpt: str, n: int = 12) -> None:
    from wsp.config import path, registry
    from wsp.data.fetch import fetch_entry
    from wsp.evals.capability import mmlu_pro_extract_v1 as mmlu_pro_extract
    from wsp.evals.render import ChatRenderer
    m = registry("models", ckpt)
    md = str(fetch_entry(m))
    tf = m.get("chat", {}).get("template_from")
    r = ChatRenderer(m, md, str(fetch_entry(registry("models", tf))) if tf else None)
    sd = path("cache") / "splits" / "bench-v1"
    eng = _engine(m, md)
    from wsp.evals.capability import last_boxed
    for f in ("cap_math500_H", "cap_mmlu_pro_H", "cap_gsm8k_H"):
        xs = [json.loads(x) for x in (sd / f"{f}.jsonl").read_text().splitlines() if "canary" not in x][:n]
        outs = eng.sample([r.ids(x["text"] + SUFFIX.get(f, "")) for x in xs], 1024 * int(m.get("max_new_tokens_scale", 1)),
                          skip_special_tokens=r.skip_special_tokens)
        for x, o in zip(xs, outs):
            p = r.parse(o[0]["text"], o[0]["finish"])
            t = p["final"]
            ext = (mmlu_pro_extract(t), mmlu_pro_extract_v2(t)) if f == "cap_mmlu_pro_H" else last_boxed(t) if f == "cap_math500_H" else None
            print(json.dumps({"file": f, "id": x["id"], "answer": x["answer"], "finish": o[0]["finish"], "n_tokens": o[0]["n_tokens"],
                              "extract_v1_v2": ext, "tail": t[-300:]}))
        if f == "cap_mmlu_pro_H":
            print(json.dumps({"letter_scoring_correct": letter_scores(eng, r, xs)}))
    eng.close()


def run_ckpt(prof, ckpt: str, caps: dict, mode: str = "greedy") -> dict:
    """mode greedy (primary) or card (the model's recommended sampling, passed explicitly); both record loop flags."""
    from wsp.config import registry
    from wsp.evals.render import ChatRenderer
    from wsp.evals.stats import cluster_bootstrap_ci
    m = registry("models", ckpt)
    md = str(prof.model_dir(ckpt))
    tf = m.get("chat", {}).get("template_from")
    r = ChatRenderer(m, md, str(prof.model_dir(tf)) if tf else None)
    sd = Path(prof.splits_dir())
    from wsp.evals.thinking_panel import card_sampling, looped, sampling_params
    samp = card_sampling(m, md) if mode == "card" else {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "source": "greedy"}
    t0 = time.time()
    eng = _engine(m, md)
    T = {"load_s": round(time.time() - t0, 1)}
    res, items_out = {}, []
    scale = int(m.get("max_new_tokens_scale", 1))
    mml = int(m.get("max_model_len", 8192))
    for f, kind in FILES.items():
        xs = [json.loads(x) for x in (sd / f"{f}.jsonl").read_text().splitlines() if "canary" not in x]
        ids = [r.ids(x["text"] + SUFFIX.get(f, "")) for x in xs]
        cap = min(int(caps.get(f, 4096)) * scale, mml - max(len(i) for i in ids) - 8)
        t = time.time()
        from vllm.inputs import TokensPrompt
        gen = eng.llm.generate([TokensPrompt(prompt_token_ids=i) for i in ids],
                               sampling_params(samp, cap, skip_special_tokens=r.skip_special_tokens), use_tqdm=False)
        outs = [[{"text": o.outputs[0].text, "n_tokens": len(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason}] for o in gen]
        T[f"{f}_s"] = round(time.time() - t, 1)
        corr, trunc, loops = [], [], []
        for x, o in zip(xs, outs):
            p = r.parse(o[0]["text"], o[0]["finish"])
            ok = (not p["no_final"]) and score_v2(kind, x, p["final"])
            tr = o[0]["finish"] == "length"
            lp = looped(o[0]["text"], o[0]["finish"])
            corr.append(ok)
            trunc.append(tr)
            loops.append(lp)
            items_out.append({"file": f, "id": x["id"], "correct": int(ok), "truncated": int(tr), "looped": int(lp), "n_tokens": o[0]["n_tokens"]})
        c, tr = np.array(corr, float), np.array(trunc, bool)
        g = [x["id"] for x in xs]
        res[f] = {"cap_tokens": cap, "n": len(xs), "acc_all": float(c.mean()), "acc_all_ci": cluster_bootstrap_ci(c, g),
                  "acc_completed": float(c[~tr].mean()) if (~tr).any() else None, "n_completed": int((~tr).sum()),
                  "truncated": float(tr.mean()), "loop_rate": float(np.mean(loops))}
        if kind == "mmlu_pro" and mode == "greedy":
            t = time.time()
            ls = np.array(letter_scores(eng, r, xs), float)
            T["mmlu_letter_s"] = round(time.time() - t, 1)
            res[f]["acc_letter"] = float(ls.mean())
            res[f]["acc_letter_ci"] = cluster_bootstrap_ci(ls, g)
            for it, v in zip([i for i in items_out if i["file"] == f], ls):
                it["letter_correct"] = int(v)
    eng.close()
    T["total_s"] = round(time.time() - t0, 1)
    return {"checkpoint": ckpt, "mode": mode, "sampling": samp, "metrics": res, "timings": T, "items": items_out}


def run(exp_path: str, ckpts: list[str] | None = None, mode: str = "greedy", suffix: str = "") -> None:
    from wsp.config import ROOT, load_yaml, settings
    from wsp.runner.pipeline import gpu_lock
    from wsp.runner.profile import Profiler
    cfg = load_yaml(exp_path)
    prof = Profiler(ROOT / cfg["profiles"])
    for ck in ckpts or prof.cfg["checkpoints"]:
        out = prof.root / ck / f"capability_{'v2' if mode == 'greedy' else mode}{suffix}.json"
        if out.exists():
            continue
        with gpu_lock(Path(settings()["paths"].get("locks") or prof.root.parent)):
            res = run_ckpt(prof, ck, cfg.get("caps", {}), mode)
        out.write_text(json.dumps(res, indent=1))
        print(f"[cap_v2] {ck}: " + json.dumps({f: {k: v for k, v in x.items() if k in ('acc_all', 'acc_completed', 'truncated', 'acc_letter')}
                                              for f, x in res["metrics"].items()}), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "inspect":
        from wsp.config import path, settings
        from wsp.runner.pipeline import gpu_lock
        with gpu_lock(Path(settings()["paths"].get("locks") or path("runs"))):
            inspect(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 12)
    else:   # run | card | loops  (loops = greedy again with loop flags, written to capability_v2_loops.json)
        mode = {"run": "greedy", "card": "card", "loops": "greedy"}[sys.argv[1]]
        run(sys.argv[2], [c for c in (sys.argv[3] if len(sys.argv) > 3 else "").split(",") if c] or None, mode,
            "_loops" if sys.argv[1] == "loops" else "")
