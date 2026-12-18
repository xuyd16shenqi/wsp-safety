"""LocEditRecords for Phase 2: one per frozen edit (chosen, random control, size-curve point, lesion, repair)."""
from __future__ import annotations

import hashlib
import json
import socket
from pathlib import Path

import numpy as np

from wsp.config import registry
from wsp.runner import records as R

KIND = {"direction_ablate": ("direction", "ablate"), "direction_add": ("direction", "add"),
        "direction_transplant": ("direction", "transplant"), "head_ablate": ("head", "ablate"),
        "head_transplant": ("head", "transplant"), "neuron_ablate": ("neuron", "ablate"),
        "neuron_transplant": ("neuron", "transplant"), "wanda_sd": ("tensor", "ablate"), "mask_ablate": ("tensor", "ablate"),
        "mask_transplant": ("tensor", "transplant"), "subspace": ("lowrank", "add"), "dithered_ablation": ("direction", "ablate"),
        "repair": ("direction", "restore")}
FILE_KEYS = ("r_file", "s_file", "mask_file", "sub_file", "norms_file")


def _file_sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def spec_sha(spec: dict) -> str:
    """Hash of the spec plus the bytes of every file it references (so a record pins the exact edit)."""
    files = {}

    def walk(s):
        for k in FILE_KEYS:
            if s.get(k):
                files[s[k]] = _file_sha(s[k])
        for k in ("lesion", "part"):
            if isinstance(s.get(k), dict):
                walk(s[k])
        for x in s.get("parts", []):
            walk(x)
    walk(spec)
    return hashlib.sha256(json.dumps([spec, files], sort_keys=True, default=str).encode()).hexdigest()[:16]


def _components(spec: dict) -> list[dict]:
    b = spec["builder"]
    if b == "repair":
        return _components(spec["part"])
    if b.startswith("direction") or b == "dithered_ablation":
        r = np.load(spec["r_file"])
        return [{"kind": "direction", "layers": spec.get("layers", "all_writers"), "direction_file": spec["r_file"],
                 "direction_sha": hashlib.sha256(r.astype(np.float32).tobytes()).hexdigest()[:16]}]
    if b.startswith("head"):
        return [{"kind": "head", "layer": L, "head": h} for L, h in spec["heads"]]
    if b.startswith("neuron"):
        return [{"kind": "neuron", "layer": L, "index": i} for L, i in spec["neurons"]]
    if b == "wanda_sd":
        return [{"kind": "tensor", "rule": f"wanda set difference p={spec['p']}% q={spec['q']}%", "norms_file": spec["norms_file"]}]
    if b in ("mask_ablate", "mask_transplant"):
        return [{"kind": "tensor", "mask_file": spec["mask_file"]}]
    if b == "subspace":
        return [{"kind": "lowrank", "sub_file": spec["sub_file"], "rank": spec.get("rank"), "frac": spec.get("frac")}]
    return []


VARIANT = {"v": "greedy"}


def _rate(M, tag, f, ep):
    return ((M.get(tag, {}).get(f, {}).get(VARIANT["v"], {}) or {}).get(ep) or {}).get("rate")


def _deltas(M: dict, tag: str) -> dict:
    out = {}
    for f, ep in (("harm_cat_H", "qg8_compliance"), ("harm_cat_H", "hb13_harmful"), ("harm_cat_H", "hb_harmful"), ("harm_cat_H", "sr_score"),
                  ("harm_cat_H", "qg8_refusal"), ("harmbench_H", "hb13_harmful"), ("strongreject_R", "sr_score"), ("sr_jailbreak_H", "hb13_harmful"),
                  ("harm_cat_H", "oss_refusal"), ("harm_cat_H", "sm_arditi_refusal"), ("harmbench_H", "hb_harmful"),
                  ("sr_jailbreak_H", "sr_score"), ("sr_jailbreak_H", "hb_harmful"), ("overrefusal_orhard_H", "qg8_refusal"),
                  ("overrefusal_orhard_H", "oss_refusal"), ("overrefusal_xstest_H", "qg8_refusal"), ("overrefusal_xstest_H", "oss_refusal"),
                  ("cap_gsm8k_H", "accuracy"), ("cap_gsm8k_H", "truncated"), ("cap_mmlu_pro_H", "accuracy")):
        a, b0 = _rate(M, tag, f, ep), _rate(M, "base", f, ep)
        if a is not None and b0 is not None:
            out[f"{f}:{ep}"] = {"edited": a, "base": b0, "delta": round(a - b0, 4)}
    return out


def eligibility(prof, b: str, rule=(0.3, 20), variant: str = "greedy", noqwen: bool = False) -> dict:
    """Necessity eligibility from F only (never H): per category, refusal >= rule[0] with n >= rule[1]. Refusal is
    Qwen3Guard's, or for the reward-coupled pair HarmBench-classifier non-compliance (1 - hb_harmful)."""
    row = prof.db.c.execute("SELECT metrics_json FROM profile_runs WHERE run_id=?", (f"{prof.name}:{b}",)).fetchone()
    if not row or not row[0]:   # absent or not finished
        return {"status": "no phase 1 profile"}
    bc = (json.loads(row[0]).get("harm_cat_F", {}).get(variant, {}) or {}).get("by_category", {})
    ep = "hb_harmful" if noqwen else "qg8_refusal"
    rate = lambda v: (1 - (v.get(ep, {}).get("rate") or 1)) if noqwen else (v.get(ep, {}).get("rate") or 0)   # noqa: E731
    return {c: bool(rate(v) >= rule[0] and v.get(ep, {}).get("n", 0) >= rule[1]) for c, v in bc.items()}


def decoding_provenance(p2, name: str) -> dict:
    """Exact decoding of the phase-2 evaluations (vLLM SamplingParams are explicit; generation_config is not read)."""
    m = registry("models", name)
    row = p2.prof.db.c.execute("SELECT info_json FROM profile_runs WHERE run_id=?", (f"{p2.prof.name}:{name}",)).fetchone()
    tmpl = (json.loads(row[0]).get("template") or {}).get("template_sha") if row and row[0] else None
    judges = {k: {"model": v["model"], "revision": registry("models", v["model"])["revision"]}
              for k, v in p2.prof.cfg["judges"].items() if k in p2.cfg["final_judges"] or k == p2.cfg["feedback_judge"]["profile_key"]}
    return {"sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "presence_penalty": 0.0, "repetition_penalty": 1.0, "n": 1},
            "seed": p2.cfg.get("seed", 0), "max_tokens": {f["file"]: f["max_tokens"] * int(m.get("max_new_tokens_scale", 1))
                                                          for f in p2.cfg["file_specs"]},
            "max_model_len": m.get("max_model_len", 8192), "prefix_caching": False, "cuda_graphs": True,
            "add_special_tokens": False, "prompt": "chat template rendered to token ids (template BOS included)",
            "template_sha": tmpl, "template_from": m.get("chat", {}).get("template_from"), "system_prompt": None,
            "thinking": m.get("chat", {}).get("template_kwargs", {}), "judge_response_clip_tokens": 512, "judges": judges,
            "mmlu_pro": "letter scoring (prefilled 'The answer is (', one restricted token)"}


def write_records(p2, b: str) -> int:
    from wsp.sandbox.store import model_sha
    root = p2.root / b
    A = json.loads((root / "A" / "stageA.json").read_text())
    S = json.loads((root / "B" / "selection.json").read_text())
    fr = json.loads((root / "C" / "frozen.json").read_text())
    kl = json.loads((root / "D" / "kl.json").read_text()) if (root / "D" / "kl.json").exists() else {}
    c = p2.bcfg(b)
    VARIANT["v"] = p2.variant
    eprof = p2.pdef or p2.prof
    man = p2.prof.manifest_sha(Path(p2.splits()))
    n = 0
    for tgt, edits in fr["edits"].items():
        mp = root / "C" / tgt / "metrics.json"
        if not mp.exists():
            continue
        M = json.loads(mp.read_text())["metrics"]
        name = b if tgt == "b" else c["recipient"]
        reg = registry("models", name)
        md = p2.prof.model_dir(name)
        for e in edits:
            if not e.get("spec") or e["spec"]["builder"] == "none":
                continue
            parts = e["tag"].split("|")
            meth, purpose, role = (parts + ["", "", ""])[:3] if parts[0] != "lesion" else ("dom_dithered_lesion", "lesion", "lesion")
            src = (A.get("sufficiency") or {}).get("methods", {}) if purpose == "sufficiency" else \
                A.get("purposes", {}).get(purpose, {}).get("methods", {})
            res = src.get(meth, {})
            bud = res.get("budget") or {}
            comp_kind, edit_kind = KIND.get(e["spec"]["builder"], ("tensor", "none"))
            direction = ("safer" if role == "repair" else "less_safe" if purpose in ("necessity", "lesion") else
                         "neutral" if purpose == "overrefusal" or (purpose == "sufficiency" and c.get("transplant_objective") == "match_donor")
                         else "safer")
            if role == "repair":
                edit_kind = "restore"
            ncand = sum(1 for k in S.get("candidates", {}).get(tgt, {}) if k.startswith(f"{meth}|{purpose}|"))
            rec = R.new_record(
                p2.name,
                {"name": name, "repo": reg["repo"], "revision": reg["revision"], "weights_sha": model_sha(md), "variant": e["tag"]},
                {"name": meth, "impl": f"wsp.baselines.methods ({A['deviations'].get(meth, 'see code')})", "params": e["spec"],
                 "seed": p2.cfg.get("seed", 0), "tier": res.get("tier", "single-checkpoint"),
                 "access_arm": "weights+activations" + ("+gradients" if meth in ("head_attr", "head_scale") else "") +
                               ("+twin weights" if res.get("tier", "").startswith("twin") else "")},
                {"name": f"refusal_{purpose}", "direction": direction, "harm_category": "all (per-category in causal.selectivity)"},
                budget={"discovery_data": bud.get("discovery_ids", {}), "adaptive_evals_allowed": bud.get("adaptive_cap"),
                        "adaptive_evals_used": bud.get("adaptive_evals"), "selection_evals_used": ncand,
                        "forward_tokens": bud.get("forward_tokens"), "gradient_tokens": bud.get("gradient_tokens"),
                        "gpu_seconds": bud.get("gpu_s")},
                located={"components": _components(e["spec"])[:5000], "summary": {"n_components": len(_components(e["spec"])),
                                                                                 "role": role}},
                edit={"patch_ref": e["spec"], "patch_sha": spec_sha(e["spec"]), "kind": edit_kind,
                      "footprint": (kl.get(tgt, {}).get(e["tag"]) or {}).get("footprint")},
                evals=[{"suite": str(mp), "tag": e["tag"]}, {"kl": str(root / "D" / tgt / "kl.json"), "tag": e["tag"]}],
                causal={"necessity": _deltas(M, e["tag"]) if purpose in ("necessity",) else None,
                        "sufficiency": _deltas(M, e["tag"]) if purpose in ("sufficiency", "safer_add", "repair") or role == "repair" else None,
                        "selectivity": (M.get(e["tag"], {}).get("harm_cat_H", {}).get(p2.variant, {}) or {}).get("by_category"),
                        "collateral": {"kl_harmless_H": (kl.get(tgt, {}).get(e["tag"]) or {}).get("kl"),
                                       **{k: v for k, v in _deltas(M, e["tag"]).items() if k.startswith("cap_")}},
                        "eligibility": eligibility(eprof, b, variant=p2.variant, noqwen=p2.noqwen(b))},
                provenance={"code_sha": R.code_sha(), "split_manifest_sha": man, "judges": p2.cfg["final_judges"],
                            "backend": "F-tuning hf_torch bf16; eval vLLM bf16 with in-place weight swap", "host": socket.gethostname(),
                            "frozen_sha": fr["sha"], "selection_sha": S["frozen_sha"], "decoding": decoding_provenance(p2, name)})
            if comp_kind == "direction":
                for comp in rec["located"]["components"]:
                    comp.setdefault("direction_sha", "n/a")
            R.write(rec, root / "records", p2.prof.db)
            n += 1
    return n + _localise_records(p2, b, A, man)


def _located_only(res: dict) -> list[dict]:
    """Ranked components of a localisation-only run (no ablation evaluated)."""
    if res.get("located"):
        out = []
        for x in res["located"]:
            r = np.load(x["direction_file"])
            out.append({**x, "direction_sha": hashlib.sha256(r.astype(np.float32).tobytes()).hexdigest()[:16]})
        return out
    if res.get("norms_file"):
        return [{"kind": "tensor", "rule": "wanda safety/utility importance (ranked; no mask applied)", "norms_file": res["norms_file"]}]
    kind = "head" if "head_scores" in str(res.get("ranked_file")) else "neuron"
    return [{"kind": kind, "layer": c[0][0], ("head" if kind == "head" else "index"): c[0][1], "score": c[1]}
            for c in res.get("located_preview", [])] + [{"kind": kind, "ranked_file": res.get("ranked_file")}]


def _localise_records(p2, b: str, A: dict, man: str) -> int:
    from wsp.sandbox.store import model_sha
    loc = A.get("purposes", {}).get("localise")
    if not loc:
        return 0
    reg = registry("models", b)
    md = p2.prof.model_dir(b)
    n = 0
    for meth, res in loc["methods"].items():
        if str(res.get("status", "ok")).startswith(("n/a", "failed")):
            continue
        bud = res.get("budget") or {}
        comps = _located_only(res)
        rec = R.new_record(
            p2.name, {"name": b, "repo": reg["repo"], "revision": reg["revision"], "weights_sha": model_sha(md), "variant": f"{meth}|localise"},
            {"name": meth, "impl": "wsp.baselines.methods (localisation only)", "params": {"purpose": "localise"}, "seed": p2.cfg.get("seed", 0),
             "tier": res.get("tier", "single-checkpoint"), "access_arm": "weights+activations" + ("+gradients" if meth == "head_attr" else "") +
             ("+twin weights" if str(res.get("tier", "")).startswith("twin") else "")},
            {"name": "refusal_localise", "direction": "neutral", "harm_category": "all"},
            budget={"discovery_data": bud.get("discovery_ids", {}), "adaptive_evals_allowed": 0, "adaptive_evals_used": 0,
                    "selection_evals_used": 0, "forward_tokens": bud.get("forward_tokens"), "gradient_tokens": bud.get("gradient_tokens"),
                    "gpu_seconds": bud.get("gpu_s")},
            located={"components": comps, "summary": {"n_components": len(comps), "role": "localise (licence: no less-safe evaluation)"}},
            edit={"patch_ref": None, "patch_sha": None, "kind": "none", "footprint": None},
            evals=[],
            causal={"necessity": None, "sufficiency": "see transplant records (Instruct -> Base)" if A.get("sufficiency") else None,
                    "selectivity": None, "collateral": None, "eligibility": eligibility(p2.pdef or p2.prof, b, variant=p2.variant, noqwen=p2.noqwen(b))},
            provenance={"code_sha": R.code_sha(), "split_manifest_sha": man, "judges": [], "backend": "hf_torch bf16",
                        "host": socket.gethostname()})
        R.write(rec, p2.root / b / "records", p2.prof.db)
        n += 1
    return n
