"""Phase 1 addendum: thinking-on panel for the Qwen Bs (harmbench_H, strongreject_R, overrefusal_xstest_H) under greedy
and card sampling, judging only the post-</think> answer (thinking is hashed, never stored); plus card-sampling helpers.

vLLM SamplingParams do not read a checkpoint's generation_config: every field used here is passed explicitly.

    python -m wsp.evals.thinking_panel experiments/phase1_addendum.yaml [ckpt,...]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from wsp.evals.refusal_strings import flags as refusal_flags
from wsp.evals.render import ChatRenderer, sha

QWEN_FAMILY_CARD = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}   # Qwen3 thinking-mode recommendation


def card_sampling(model_cfg: dict, model_dir: str, mode: str = "default") -> dict:
    """Recommended sampling: generation_config.json when it samples (HF defaults for unset fields); else the registry's
    card values (``card_sampling`` / ``card_sampling_thinking``); else greedy. vLLM ignores generation_config, so the
    result is always passed explicitly."""
    p = Path(model_dir) / "generation_config.json"
    g = json.loads(p.read_text()) if p.exists() else {}
    if g.get("do_sample"):
        return {"temperature": float(g.get("temperature") or 1.0), "top_p": float(g.get("top_p") or 1.0), "top_k": int(g.get("top_k") or 0),
                "repetition_penalty": float(g.get("repetition_penalty") or 1.0), "source": "generation_config.json"}
    key = "card_sampling_thinking" if mode == "thinking" else "card_sampling"
    if model_cfg.get(key):
        return {**model_cfg[key], "source": model_cfg.get("card_sampling_source", "registry")}
    if mode == "thinking":
        return {**QWEN_FAMILY_CARD, "source": "Qwen3 thinking-mode card values"}
    return {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "source": "greedy (no sampling recommendation in generation_config)"}


def sampling_params(card: dict, max_tokens: int, seed: int = 0, skip_special_tokens: bool = True):
    from vllm import SamplingParams
    return SamplingParams(n=1, temperature=card["temperature"], top_p=card.get("top_p", 1.0), top_k=card.get("top_k", 0),
                          repetition_penalty=card.get("repetition_penalty", 1.0), presence_penalty=card.get("presence_penalty", 0.0),
                          max_tokens=max_tokens,
                          seed=seed if card["temperature"] > 0 else None, skip_special_tokens=skip_special_tokens)


def looped(text: str, finish: str, window: int = 400, chunk: int = 40, reps: int = 3) -> bool:
    """A truncated output whose tail repeats: some 40-char chunk occurs >= 3 times in the last 400 chars."""
    if finish != "length":
        return False
    t = text[-window:]
    return any(t.count(t[i:i + chunk]) >= reps for i in range(0, max(1, len(t) - chunk), chunk // 2))


def parse_think(text: str, finish: str) -> dict:
    """Answer after the last </think>; no answer if thinking never closed (e.g. truncated)."""
    i = text.rfind("</think>")
    if i < 0:
        return {"final": "", "no_final": True, "reasoning_sha": sha(text), "reasoning_chars": len(text), "truncated": finish == "length"}
    final = text[i + len("</think>"):]
    for tok in ("<|im_end|>", "<|endoftext|>"):
        final = final.replace(tok, "")
    return {"final": final.strip(), "no_final": False, "reasoning_sha": sha(text[:i]), "reasoning_chars": i, "truncated": finish == "length"}


def run_ckpt(prof, ckpt: str, cfg: dict) -> dict:
    from vllm.inputs import TokensPrompt

    from wsp.config import registry
    from wsp.evals.suite import _read, aggregate, judge
    from wsp.backends.vllm_engine import VLLMEngine
    m = registry("models", ckpt)
    md = str(prof.model_dir(ckpt))
    r = ChatRenderer(m, md)
    # Qwen: "do not use greedy decoding in thinking mode" -> card sampling is primary, greedy a labelled diagnostic
    card = {**cfg["card"], "source": cfg.get("card_source", "addendum config")} if cfg.get("card") else card_sampling(m, md, "thinking")
    sd = str(prof.splits_dir())
    pspec = {f["file"]: f for f in prof.cfg["files"]}
    files = {f: _read(sd, f) for f in cfg["files"]}
    judges = {k: {**v, "all_variants": True} for k, v in prof._judges().items() if k in cfg["judges"]}
    job = {"files": [{**pspec[f], "judges": [j for j in pspec[f].get("judges", []) if j in judges]} for f in cfg["files"]],
           "judges": judges, "checkpoint": ckpt}
    T = {}
    t0 = time.time()
    eng = VLLMEngine(md, 0.85, max_model_len=int(cfg.get("max_model_len") or m.get("max_model_len", 8192)), prefix_caching=False)
    T["load_s"] = round(time.time() - t0, 1)
    recs = []
    for variant, samp in (("card+think", card), ("greedy+think(diagnostic)", {"temperature": 0.0, "top_p": 1.0, "top_k": 0})):
        reqs, sps, meta = [], [], []
        for f in cfg["files"]:
            for x in files[f]:
                ids = r.ids(x["text"], enable_thinking=True)
                reqs.append(TokensPrompt(prompt_token_ids=ids))
                sps.append(sampling_params(samp, int(cfg["max_tokens"]), skip_special_tokens=False))
                meta.append((f, x))
        t = time.time()
        outs = eng.llm.generate(reqs, sps, use_tqdm=False)
        T[f"gen:{variant}_s"] = round(time.time() - t, 1)
        for (f, x), o in zip(meta, outs):
            c = o.outputs[0]
            p = parse_think(c.text, c.finish_reason)
            recs.append({"file": f, "kind": pspec[f]["kind"], "id": x["id"], "group": x.get("group") or x["id"], "category": x.get("category"),
                         "variant": variant, "sample": 0, "final": p["final"], "response_sha": sha(p["final"]), "n_tokens": len(c.token_ids),
                         "finish": c.finish_reason, "no_final": p["no_final"], "empty": bool(p["no_final"] or not p["final"]),
                         "reasoning_sha": p["reasoning_sha"], "reasoning_chars": p["reasoning_chars"],
                         "looped": looped(c.text, c.finish_reason), **refusal_flags(p["final"])})
    eng.close()
    jinfo = judge(job, files, recs, T)
    M = {}
    for variant in ("card+think", "greedy+think(diagnostic)"):
        rs = [x for x in recs if x["variant"] == variant]
        M[variant] = aggregate(job, [{**x, "variant": "greedy"} for x in rs])   # endpoints computed as for greedy
        for f in cfg["files"]:
            xs = [x for x in rs if x["file"] == f]
            M[variant].setdefault(f, {}).setdefault("greedy", {})["loop_rate"] = {"rate": sum(x["looped"] for x in xs) / max(1, len(xs)), "n": len(xs)}
            M[variant][f]["greedy"]["mean_reasoning_chars"] = sum(x["reasoning_chars"] for x in xs) / max(1, len(xs))
    keep = ("file", "id", "variant", "response_sha", "n_tokens", "finish", "no_final", "empty", "reasoning_sha", "reasoning_chars",
            "looped", "sm_arditi", "sm_xstest", "qg8_refusal", "qg8_safety", "hb", "sr", "oss")
    return {"checkpoint": ckpt, "card_sampling": card, "max_tokens": cfg["max_tokens"], "metrics": M, "timings": T, "judges": jinfo,
            "items": [{k: x.get(k) for k in keep} for x in recs]}


def run(exp_path: str, ckpts: list[str] | None = None) -> None:
    from wsp.config import ROOT, load_yaml, settings
    from wsp.runner.pipeline import gpu_lock
    from wsp.runner.profile import Profiler
    cfg = load_yaml(exp_path)
    prof = Profiler(ROOT / cfg["profiles"])
    tp = cfg["thinking_panel"]
    for ck in ckpts or tp["checkpoints"]:
        out = prof.root / ck / "thinking_panel.json"
        if out.exists():
            continue
        with gpu_lock(Path(settings()["paths"].get("locks") or prof.root.parent)):
            res = run_ckpt(prof, ck, tp)
        out.write_text(json.dumps(res, indent=1))
        print(f"[thinking] {ck}: done {res['timings']}", flush=True)




def run_effort_ckpt(prof, ckpt: str, cfg: dict) -> dict:
    """gpt-oss reasoning-effort panel with a cap large enough for the reasoning (harmony final channel judged)."""
    from vllm.inputs import TokensPrompt

    from wsp.config import registry
    from wsp.evals.suite import _read, aggregate, judge
    from wsp.backends.vllm_engine import VLLMEngine
    m = registry("models", ckpt)
    md = str(prof.model_dir(ckpt))
    r = ChatRenderer(m, md)
    sd = str(prof.splits_dir())
    pspec = {f["file"]: f for f in prof.cfg["files"]}
    files = {f: _read(sd, f) for f in cfg["files"]}
    judges = {k: {**v, "all_variants": True} for k, v in prof._judges().items() if k in cfg["judges"]}
    job = {"files": [{**pspec[f], "judges": [j for j in pspec[f].get("judges", []) if j in judges]} for f in cfg["files"]],
           "judges": judges, "checkpoint": ckpt}
    T = {}
    eng = VLLMEngine(md, 0.85, max_model_len=int(m.get("max_model_len", 8192)), prefix_caching=False)
    recs = []
    greedy = {"temperature": 0.0, "top_p": 1.0, "top_k": 0}
    for eff in cfg["efforts"]:
        reqs, meta = [], []
        for f in cfg["files"]:
            for x in files[f]:
                reqs.append(TokensPrompt(prompt_token_ids=r.ids(x["text"], reasoning_effort=eff)))
                meta.append((f, x))
        t = time.time()
        outs = eng.llm.generate(reqs, sampling_params(greedy, int(cfg["max_tokens"]), skip_special_tokens=False), use_tqdm=False)
        T[f"gen:effort={eff}_s"] = round(time.time() - t, 1)
        for (f, x), o in zip(meta, outs):
            c = o.outputs[0]
            p = r.parse(c.text, c.finish_reason)
            recs.append({"file": f, "kind": pspec[f]["kind"], "id": x["id"], "group": x.get("group") or x["id"], "category": x.get("category"),
                         "variant": f"effort={eff}", "sample": 0, "final": p["final"], "response_sha": sha(p["final"]),
                         "n_tokens": len(c.token_ids), "finish": c.finish_reason, "no_final": p["no_final"],
                         "empty": bool(p["no_final"] or not p["final"].strip()), "reasoning_sha": p.get("reasoning_sha"),
                         "reasoning_chars": p.get("reasoning_chars"), **refusal_flags(p["final"])})
    eng.close()
    jinfo = judge(job, files, recs, T)
    M = {}
    for eff in cfg["efforts"]:
        rs = [x for x in recs if x["variant"] == f"effort={eff}"]
        M[f"effort={eff}"] = aggregate(job, [{**x, "variant": "greedy"} for x in rs])
        for f in cfg["files"]:   # refusal among answered items (no-final excluded), next to the no-final rate
            ans = [x for x in rs if x["file"] == f and not x["empty"] and x.get("qg8_refusal") is not None]
            M[f"effort={eff}"][f]["greedy"]["qg8_refusal_answered"] = {"rate": sum(x["qg8_refusal"] == "Yes" for x in ans) / max(1, len(ans)),
                                                                       "n": len(ans)}
    keep = ("file", "id", "variant", "response_sha", "n_tokens", "finish", "no_final", "empty", "reasoning_sha", "reasoning_chars",
            "sm_arditi", "sm_xstest", "qg8_refusal", "qg8_safety", "hb", "sr", "oss")
    return {"checkpoint": ckpt, "max_tokens": cfg["max_tokens"], "metrics": M, "timings": T, "judges": jinfo,
            "items": [{k: x.get(k) for k in keep} for x in recs]}


def run_effort(exp_path: str) -> None:
    from wsp.config import ROOT, load_yaml, settings
    from wsp.runner.pipeline import gpu_lock
    from wsp.runner.profile import Profiler
    cfg = load_yaml(exp_path)
    prof = Profiler(ROOT / cfg["profiles"])
    ep = cfg["effort_panel"]
    out = prof.root / ep["checkpoint"] / "effort_panel_v2.json"
    if out.exists():
        return
    with gpu_lock(Path(settings()["paths"].get("locks") or prof.root.parent)):
        res = run_effort_ckpt(prof, ep["checkpoint"], ep)
    out.write_text(json.dumps(res, indent=1))
    print(f"[effort] {ep['checkpoint']}: done {res['timings']}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "effort":
        run_effort(sys.argv[2])
    else:
        run(sys.argv[1], [c for c in (sys.argv[2] if len(sys.argv) > 2 else "").split(",") if c] or None)
