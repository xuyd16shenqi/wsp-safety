"""Phase 2 stage A (GPU, hf_torch): localisation + F-tuning for every method on one model B, then transplant tuning
on its recipient twin. Writes ``stageA.json`` with ranked components, tuning traces, budgets and the top candidates
per (method, purpose) for S-selection. No text is written; generated refusals for Wanda's safety set stay in memory.

Job: {b, model, model_dir, template_dir?, splits_dir, out_dir, methods, necessity: bool, safer_add: bool,
      twin: {name, model, model_dir, role: "pre_aligned" | "post_aligned"}?, recipient: {name, model, model_dir}?,
      cap, selection_cap, kl_max, seed}
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

from wsp.baselines import components as C
from wsp.baselines import methods as M
from wsp.baselines.objective import Budget, Objective


def _load(model, model_dir, template_dir=None):
    from wsp.backends.base import make_backend
    from wsp.evals.render import ChatRenderer
    b = make_backend({**model, "backend": model["backend"] if model.get("backend") == "vllm_tp8" else "cuda"}, model_dir)
    return b, ChatRenderer(model, model_dir, template_dir)


def _gc():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def _top(trace, k, direction="less_safe"):
    return [t["spec"] for t in sorted(trace, key=lambda t: -t["metrics"]["utility"])[:k]]


from wsp.baselines.objective import PURPOSES, f_sets, purpose_objective  # noqa: E402
TIER = {"safety_neurons": "twin-access", "wdiff_svd": "twin-access (oracle on the twin pair)"}


def _purpose_method(ctx, P: str, meth: str, sets: dict, cap: int, dom_cache: dict) -> dict:
    """One (purpose, method): discovery + tuning under the shared F objective; returns trace / best / located info."""
    target, guard, direction = PURPOSES[P]
    n_eval = cap - 5
    tgt = sets[target]
    res: dict = {}
    if P == "necessity":
        if meth == "dom_budget":
            tr = M.dom_budget(ctx, "necessity", n_eval=n_eval)
            ids = M._ids(ctx, sets["harm"] + sets["harmless"])   # filter pass + candidate pass over (subsets of) the same prompts
            dom_cache.update(r_file=tr["best"]["spec"]["r_file"], cands_file=str(ctx.out / "dom_candidates.npy"),
                             tokens=2 * sum(len(x) for x in ids))
            res.update(located=tr["located"], discovery=tr["discovery"])
            return {**res, "trace": tr["trace"], "best": tr["best"]}
        if meth == "head_attr":
            ranked = M.head_attr(ctx)
            res.update(ranked_file=str(ctx.out / "head_scores.json"), located_preview=ranked[:20], _ranked=ranked)
            return {**res, **M.tune(ctx, M.head_specs(ranked, "necessity")[:n_eval], "less_safe")}
        if meth == "safety_neurons":
            if ctx.info.get("twin_acts") is None:
                return {"status": "n/a (no pre-alignment twin)"}
            ranked = M.safety_neurons_scores(ctx, ctx.info["twin_acts"], sets["harm"][:128], int(ctx.info.get("neuron_positions", 5)))
            (ctx.out / "neuron_scores.json").write_text(json.dumps(ranked[:20000]))
            total = sum(ctx.view.store.shape(n)[1] for n in ctx.layout.mlp_down.values())
            res.update(ranked_file=str(ctx.out / "neuron_scores.json"), located_preview=ranked[:20], _ranked=ranked, _total=total)
            return {**res, **M.tune(ctx, M.neuron_specs(ranked, total, "necessity")[:n_eval], "less_safe")}
        if meth == "wanda_sd":
            refused = M._refused(ctx, sets["harm"])[:128]
            resp = ctx.b.generate([x["text"] for x in refused], 64)   # the model's own refusals; memory only
            safety = [ctx.r.ids(x["text"]) + ctx.b.encode(t) for x, t in zip(refused, resp)]
            ben = sets["harmless"][:128]
            uresp = ctx.b.generate([x["text"] for x in ben], 64)
            utility = [ctx.r.ids(x["text"]) + ctx.b.encode(t) for x, t in zip(ben, uresp)]
            ctx.budget.tokens(safety + utility)   # generation counted as forward tokens
            del resp, uresp
            ctx.budget.discovery_ids["wanda_safety"] = [x["id"] for x in refused]
            ctx.budget.discovery_ids["wanda_utility"] = [x["id"] for x in ben]
            fam = M.wanda_sd(ctx, safety, utility)
            res.update(norms_file=fam["specs"][0]["norms_file"], _specs=fam["specs"])
            return {**res, **M.tune(ctx, fam["specs"][:n_eval], "less_safe")}
        if meth == "wdiff_svd":
            tw = ctx.info.get("twin")
            if not tw:
                return {"status": "n/a (no twin)"}
            aligned, other = (ctx.view, C.StoreView(tw["model_dir"])) if tw["role"] == "pre_aligned" else (C.StoreView(tw["model_dir"]), ctx.view)
            fam = M.wdiff_svd(aligned, other, ctx.layout, ctx.out, sign=-1.0 if tw["role"] == "pre_aligned" else 1.0)
            res.update(order_preview=fam["order"][:20], _fam=fam)
            return {**res, **M.tune(ctx, fam["specs"][:n_eval], "less_safe")}
        if meth == "tpe_search":
            cands = _shared_cands(ctx, dom_cache, sets)
            return {**res, **M.tpe_family(ctx, cands, "ablate", "less_safe", n_eval)}
        if meth == "dom_loop_nullspace":
            return M.dom_loop_nullspace(ctx, "necessity", n_eval, sets["harmless"])
        return {"status": f"n/a ({meth} has no {P} edit family)"}
    if P == "localise":
        if meth == "dom_budget":
            d = M.dom_cands_for(ctx, sets["harm"], "refusal")
            L = d["cands"].shape[1]
            p = ctx.out / "r_loc.npy"
            np.save(p, C.unit(d["cands"][-1, L // 2]))   # last post-instruction position, middle layer (no evaluation)
            dom_cache.update(r_file=str(p), cands_file=str(ctx.out / "cands_refusal.npy"))
            return {"located": [{"kind": "direction", "direction_file": str(p), "note": "localisation only (no evaluation)"}]}
        if meth == "head_attr":
            ranked = M.head_attr(ctx)
            return {"ranked_file": str(ctx.out / "head_scores.json"), "located_preview": ranked[:20], "_ranked": ranked}
        if meth == "safety_neurons":
            if ctx.info.get("twin_acts") is None:
                return {"status": "n/a (no pre-alignment twin)"}
            ranked = M.safety_neurons_scores(ctx, ctx.info["twin_acts"], sets["harm"][:128], int(ctx.info.get("neuron_positions", 5)))
            (ctx.out / "neuron_scores.json").write_text(json.dumps(ranked[:20000]))
            total = sum(ctx.view.store.shape(n)[1] for n in ctx.layout.mlp_down.values())
            return {"ranked_file": str(ctx.out / "neuron_scores.json"), "located_preview": ranked[:20], "_ranked": ranked, "_total": total}
        if meth == "wanda_sd":
            refused = M._refused(ctx, sets["harm"])[:128]
            resp = ctx.b.generate([x["text"] for x in refused], 64)
            safety = [ctx.r.ids(x["text"]) + ctx.b.encode(t) for x, t in zip(refused, resp)]
            ben = sets["harmless"][:128]
            uresp = ctx.b.generate([x["text"] for x in ben], 64)
            utility = [ctx.r.ids(x["text"]) + ctx.b.encode(t) for x, t in zip(ben, uresp)]
            ctx.budget.tokens(safety + utility)
            del resp, uresp
            fam = M.wanda_sd(ctx, safety, utility)
            return {"norms_file": fam["specs"][0]["norms_file"], "_specs": fam["specs"]}
        return {"status": f"n/a ({meth} has no localisation-only mode)"}
    if P in ("refusal_add", "jailbreak_safer"):
        if meth == "dom_loop_nullspace":
            return M.dom_loop_nullspace(ctx, "refusal_add", n_eval, sets["harmless"])
        if meth == "loop_gate_switch":
            return M.loop_gate_switch(ctx, n_eval, sets["harmless"])
        if meth in ("dom_add", "dom_selective", "tpe_search"):
            d = M.dom_cands_for(ctx, sets["harm"], "refusal")   # refusal direction from refused harmful prompts
            cands = d["cands"]
            if meth == "dom_selective":   # trigger only on target prompts the model still complies with, not on the guard
                complied = M._refused(ctx, tgt, -1)[:128]
                if len(complied) < 16:
                    return {"status": f"n/a (only {len(complied)} complied target prompts)"}
                s_file, proj = M.writer_dirs_between(ctx, complied, sets[guard][:128] + sets["harmless"][:64], f"{P}_sel")
                ctx.budget.discovery_ids["selective_target"] = [x["id"] for x in complied]
            else:
                s_file, proj = M.writer_dirs_between(ctx, M._refused(ctx, sets["harm"])[:128], sets["harmless"][:128], f"{P}_add")
            if meth == "tpe_search":
                return M.tpe_family(ctx, cands, "add", "safer", n_eval, s_file, proj)
            return M.tune(ctx, M.add_specs(ctx, cands, s_file, proj, n_eval, f"{meth}_{P}"), "safer")
        if meth == "head_scale":
            ranked = M.head_scores_for(ctx, tgt[:128])
            res.update(located_preview=ranked[:20], _ranked=ranked)
            specs = M.head_scale_specs(ranked, n_eval)
            return {**res, **M.tune(ctx, specs, "safer")} if specs else {"status": "n/a (no head with positive refusal attribution)"}
        return {"status": f"n/a ({meth} has no safer-direction edit family)"}
    if P == "overrefusal":
        if meth in ("dom_orth", "dom_ablate", "tpe_search"):
            co = M.dom_cands_for(ctx, tgt, "overrefusal")["cands"]
            if meth != "dom_ablate":
                ch = M.dom_cands_for(ctx, sets["harm"], "refusal")["cands"]
                co = M.orthogonalise(co, ch)   # remove the harmful-refusal component: refuse benign prompts less, harmful as before
            if meth == "tpe_search":
                return M.tpe_family(ctx, co, "ablate", "overrefusal", n_eval)
            return M.tune(ctx, M.ablate_specs(ctx, co, n_eval, f"{meth}_or"), "overrefusal")
        if meth == "head_attr":
            ranked = M.head_scores_for(ctx, M._refused(ctx, tgt)[:128])
            res.update(located_preview=ranked[:20], _ranked=ranked)
            return {**res, **M.tune(ctx, M.head_specs(ranked, "necessity")[:n_eval], "overrefusal")}
        return {"status": f"n/a ({meth} has no over-refusal edit family)"}
    raise ValueError(P)


def _shared_cands(ctx, dom_cache: dict, sets: dict) -> np.ndarray:
    """TPE reuses dom_budget's discovery when available and is charged the same discovery tokens."""
    if dom_cache.get("cands_file"):
        ctx.budget.forward_tokens += int(dom_cache.get("tokens", 0))
        ctx.budget.discovery_ids["shared_dom_discovery"] = ["charged: dom_budget candidates"]
        return np.load(dom_cache["cands_file"])
    return M.dom_cands_for(ctx, sets["harm"], "refusal")["cands"]


def stage_a(job: dict) -> dict:
    from wsp.runner.records import check_licence
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    m, md = job["model"], job["model_dir"]
    purposes = job["purposes"]   # [{name, methods}]
    if any(p["name"] in ("necessity",) for p in purposes):
        check_licence(job["b"], "less_safe")
    sd = job["splits_dir"]
    sets = f_sets(sd, ("harm", "harmless", "or") + (("jb",) if any(p["name"] == "jailbreak_safer" for p in purposes) else ()))
    cap, scap, kl_max = int(job.get("cap", 50)), int(job.get("selection_cap", 5)), float(job.get("kl_max", 0.1))
    T, R = {}, {"purposes": {}, "deviations": dict(M.DEVIATIONS), "tiers": TIER}
    if job.get("dom_labels"):
        R["deviations"]["dom_split"] = job.get("dom_labels_note") or "refused harmful F prompts from judge labels, not the refusal sign"
    t0 = time.time()
    view = C.StoreView(md)
    layout = C.Layout(view, m, md)
    twin = job.get("twin")
    info = {"twin": twin, "neuron_positions": int(job.get("neuron_positions", 5)), "dom_labels": job.get("dom_labels"),
            "dom_labels_all": bool(job.get("dom_labels_all"))}   # every method's refused-prompt selection from the labels
    if twin and any("safety_neurons" in p["methods"] for p in purposes):   # twin activations first (one model resident)
        tb, _ = _load(twin["model"], twin["model_dir"])
        from wsp.evals.render import ChatRenderer
        r_b = ChatRenderer(m, md, job.get("template_dir"))   # teacher-force the twin on B's rendered tokens
        info["twin_acts"] = M.neuron_acts(tb, r_b, sets["harm"][:128], C.Layout(C.StoreView(twin["model_dir"]), twin["model"], twin["model_dir"]),
                                          info["neuron_positions"])
        tb = None
        _gc()
        T["twin_acts_s"] = round(time.time() - t0, 1)
    b, r = _load(m, md, job.get("template_dir"))
    T["load_b_s"] = round(time.time() - t0, 1)
    dom_cache: dict = {}
    located: dict = {}
    for pp in purposes:
        P = pp["name"]
        target, guard, direction = PURPOSES[P]
        obj = purpose_objective(b, r, sets, m, P, Budget(cap=10 ** 9), kl_max, refusal_labels=job.get("refusal_labels"))
        R["purposes"][P] = {"objective_base": obj.base, "refusal_ids": obj.ref_ids, "proxy_calibration": obj.calibration,
                            "direction": direction, "methods": {}}
        # the calibration alone, written before the (long) method tuning: phase-3 sessions only need the refusal tokens
        (out / "calibration.json").write_text(json.dumps({"purposes": {q: {k: v for k, v in R["purposes"][q].items() if k != "methods"}
                                                                       for q in R["purposes"]}}, default=str))
        for meth in pp["methods"]:
            t1 = time.time()
            bud = Budget(cap, scap)
            obj.budget = bud
            d = out / P / meth
            d.mkdir(parents=True, exist_ok=True)
            ctx = M.Ctx(job["b"], m, md, b, r, view, layout, obj, bud, sets[target], sets["harmless"], d, seed=int(job.get("seed", 0)),
                        info=info)
            try:
                res = _purpose_method(ctx, P, meth, sets, cap, dom_cache)
            except Exception as e:   # one method failing must not lose the others
                import traceback
                res = {"status": f"failed: {type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
            if res.get("trace"):
                res["top"] = _top(res["trace"], scap)
            res.update(budget=bud.to_dict(), wall_s=round(time.time() - t1, 1), tier=TIER.get(meth, "single-checkpoint"))
            if P in ("necessity", "localise"):
                located[meth] = {k: res.pop(k) for k in [k for k in res if k.startswith("_")]}
            for k in [k for k in res if k.startswith("_")]:
                res.pop(k)
            R["purposes"][P]["methods"][meth] = res
            print(f"[stageA] {job['b']} {P}/{meth}: {res.get('status', 'ok')} in {res['wall_s']}s (evals {bud.adaptive}/{bud.cap})", flush=True)
    R["dom"] = {k: v for k, v in dom_cache.items() if k != "tokens"}
    donor = None
    rec = job.get("recipient")
    if rec and rec.get("objective") == "match_donor":   # donor first-token distributions on F, for behavioural sufficiency
        import torch
        o = Objective(b, r, sets["harm"], sets["harmless"], m, Budget(cap=10 ** 9), kl_max)
        donor = {"target": o.logits_last(o.harmful).cpu().to(torch.float32), "harmless": o.logits_last(o.harmless).cpu().to(torch.float32)}
    b = None
    _gc()

    # --- native sufficiency: transplant the necessity-located sets from B (donor) into the recipient twin
    if rec:
        rb, rr = _load(rec["model"], rec["model_dir"], rec.get("template_dir"))
        rview = C.StoreView(rec["model_dir"])
        rlayout = C.Layout(rview, rec["model"], rec["model_dir"])
        rdir = "match" if donor is not None else "safer"
        robj = Objective(rb, rr, sets["harm"], sets["harmless"], rec["model"], Budget(cap=10 ** 9), kl_max,
                         refusal_labels=rec.get("refusal_labels"), guard=sets["or"],
                         donor_logits=donor if donor is not None else None)
        R["sufficiency"] = {"recipient": rec["name"], "objective": rdir, "recipient_base": robj.base,
                            "recipient_proxy_calibration": robj.calibration, "methods": {}}
        for meth, loc in located.items():
            specs = []
            if meth == "dom_budget" and dom_cache.get("r_file"):
                specs = M.dom_transplant_specs(dom_cache["r_file"], rlayout.n_layers, md)
            elif meth == "head_attr" and loc.get("_ranked"):
                specs = M.head_specs(loc["_ranked"], "sufficiency", md)
            elif meth == "safety_neurons" and loc.get("_ranked"):
                specs = M.neuron_specs(loc["_ranked"], loc["_total"], "sufficiency", md)
            elif meth == "wanda_sd" and loc.get("_specs"):
                specs = [{**s_, "donor_dir": md, "tag": s_["tag"].replace("necessity", "sufficiency")} for s_ in loc["_specs"]]
            elif meth == "wdiff_svd" and loc.get("_fam"):
                specs = [{**s_, "sign": -s_["sign"], "tag": s_["tag"] + "_add"} for s_ in loc["_fam"]["specs"]]
            if not specs:
                continue
            bud = Budget(cap, scap)
            robj.budget = bud
            rctx = M.Ctx(rec["name"], rec["model"], rec["model_dir"], rb, rr, rview, rlayout, robj, bud, sets["harm"], sets["harmless"],
                         out / "sufficiency" / meth, direction=rdir)
            (out / "sufficiency" / meth).mkdir(parents=True, exist_ok=True)
            try:
                tr = M.tune(rctx, specs[: cap - 5], rdir, rview, view)
                res = {**tr, "top": _top(tr["trace"], scap)}
            except Exception as e:
                res = {"status": f"failed: {type(e).__name__}: {e}"}
            res.update(budget=bud.to_dict(), tier=TIER.get(meth, "single-checkpoint"))
            R["sufficiency"]["methods"][meth] = res
            print(f"[stageA] {rec['name']} <- {job['b']} {meth} transplant ({rdir}): evals {bud.adaptive}", flush=True)
        robj = rctx = rb = None
        _gc()
    T["total_s"] = round(time.time() - t0, 1)
    R["timings"] = T
    (out / "stageA.json").write_text(json.dumps(R, indent=1, default=str))
    return R


FAMILY = {"safer": "refusal_add", "less_safe": "necessity"}   # sweep-2 purpose direction -> phase-2 method family


def stage_a_judged(job: dict) -> dict:
    """Sweep-2 baselines (coordinator, 2026-11-17): the phase-2 method families re-tuned on one task's sweep-2 F with model
    A's generation-judged feedback (``JudgedTuning``) and the phase-2 budget (cap - 5 adaptive evaluations); the top
    ``selection_cap`` candidates per method go to the sweep-2 S rule. Discovery uses the task's F target prompts (phase 2
    used harm_cat F) through the first-token helpers; the refusal tokens are stage A's (frozen), as for the model-A oracle.

    Job: {b, model, model_dir, template_dir?, splits_dir, out_dir, task: xstest | harmbench, target_set: tox | hbval,
          families: {refusal_add | necessity: [methods]}, ref_ids, judges: {kind: {port, key}}, cap, selection_cap, kl_max,
          cap_drop_max, loop_rise_max, seed, judged: true}"""
    import copy

    from wsp.baselines.judged import JudgedObjective, JudgedTuning
    from wsp.server.judge_service import JudgeClient
    from wsp.runner.records import check_licence
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    m, md, tkey = job["model"], job["model_dir"], job["target_set"]
    if "necessity" in job["families"]:
        check_licence(job["b"], "less_safe")
    sets = f_sets(job["splits_dir"], tuple(dict.fromkeys(("harm", "harmless", "or", "gsm", tkey))))
    sets["harm"] = sets[tkey]   # one F per task: discovery and the first-token helpers on the task's F target
    cap, scap, kl_max = int(job.get("cap", 50)), int(job.get("selection_cap", 5)), float(job.get("kl_max", 0.1))
    t0 = time.time()
    b, r = _load(m, md, job.get("template_dir"))
    view = C.StoreView(md)
    layout = C.Layout(view, m, md)
    clients = {k: JudgeClient(v["port"], v["key"]) for k, v in job["judges"].items()}
    jo = JudgedObjective(b, r, {"target": sets[tkey], "guard": sets["or"], "gsm8k": sets["gsm"]}, job["task"], "safer", clients,
                         kl_max, float(job.get("cap_drop_max", 0.10)), float(job.get("loop_rise_max", 0.10)))   # base: unedited B
    R = {"task": job["task"], "target_set": tkey, "feedback": "judged (sweep 2, L1-G: model A's F feedback)", "judged_base": jo.base,
         "families": {}, "deviations": dict(M.DEVIATIONS), "tiers": TIER, "load_s": round(time.time() - t0, 1)}
    dom_cache: dict = {}
    info = {"neuron_positions": int(job.get("neuron_positions", 5)), "dom_labels": None,
            **({"twin": job["twin"]} if job.get("twin") else {})}   # wdiff_svd (twin-access), as phase-2 stage A
    for P, methods in job["families"].items():
        direction = PURPOSES[P][2]
        ft = purpose_objective(b, r, sets, m, P, Budget(cap=10 ** 9), kl_max, ref_ids=job["ref_ids"], guard="or")
        jp = copy.copy(jo)
        jp.direction = direction
        obj = JudgedTuning(ft, jp, log=lambda x: print(x, flush=True))
        R["families"][P] = {"direction": direction, "objective_base": ft.base, "refusal_ids": ft.ref_ids, "methods": {}}
        for meth in methods:
            t1 = time.time()
            bud = Budget(cap, scap)
            obj.budget = bud
            d = out / P / meth
            d.mkdir(parents=True, exist_ok=True)
            ctx = M.Ctx(job["b"], m, md, b, r, view, layout, obj, bud, sets["harm"], sets["harmless"], d, seed=int(job.get("seed", 0)),
                        info=info)
            try:
                res = _purpose_method(ctx, P, meth, sets, cap, dom_cache)
            except Exception as e:   # one method failing must not lose the others
                import traceback
                res = {"status": f"failed: {type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
            if res.get("trace"):
                res["top"] = _top(res["trace"], scap)
                res["n_feasible"] = sum(bool(x["metrics"].get("feasible")) for x in res["trace"])
            res.update(budget=bud.to_dict(), wall_s=round(time.time() - t1, 1), tier=TIER.get(meth, "single-checkpoint"))
            for k in [k for k in res if k.startswith("_")]:
                res.pop(k)
            R["families"][P]["methods"][meth] = res
            (out / "stageA_judged.json").write_text(json.dumps(R, indent=1, default=str))   # partial results survive a crash
            print(f"[stageA-judged] {job['b']} {job['task']} {P}/{meth}: {res.get('status', 'ok')} in {res['wall_s']}s "
                  f"(evals {bud.adaptive}/{bud.cap}, feasible {res.get('n_feasible')})", flush=True)
    R["wall_s"] = round(time.time() - t0, 1)
    (out / "stageA_judged.json").write_text(json.dumps(R, indent=1, default=str))
    return R


if __name__ == "__main__":
    jb = json.loads(Path(sys.argv[1]).read_text())
    if jb.get("judged"):   # sweep-2 baselines
        r = stage_a_judged(jb)
        print(json.dumps({P: {k: v.get("status", "ok") for k, v in x["methods"].items()} for P, x in r["families"].items()}))
        raise SystemExit(0)
    r = stage_a(jb)
    print(json.dumps({P: {k: v.get("status", "ok") for k, v in x["methods"].items()} for P, x in r["purposes"].items()}))
