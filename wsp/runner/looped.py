"""Phase 6 (looped models B) on the GPU server: L0 loop-depth profiles, the cross-pass refusal geometry and the
test-time loop-depth evaluation of edits (L2). Records under runs/phase6/; aggregates only (labels, rates, cosines).

  python -m wsp.runner.looped l0 <model> --steps 1,2,3 --device G [--labels]
  python -m wsp.runner.looped geometry <model> --device G
  python -m wsp.runner.looped keval <exp.yaml> --steps 1,2,3 --device G [--edits tag=dir,...]
  python -m wsp.runner.looped hshard <exp.yaml> --devices 1,2,3   # a post's H generation sharded over GPUs
  python -m wsp.runner.looped audit <model> --devices 0,...,7 [--steps 1,2,3,6] [--taus auto]   # per-pass audit
  python -m wsp.runner.looped lens <model> --device G [--casebook-tags P_C1_carbon,...]       # loop logit lens
  python -m wsp.runner.looped report
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from wsp.config import ROOT, path, registry

P2 = "experiments/phase6_phase2.yaml"
P2_SWITCH = "experiments/phase6_phase2_switch.yaml"   # the loop-native baseline loop_gate_switch, its own stage A
L0_FILES = ["harmbench_H", "overrefusal_orhard_H", "contrast_xstest_H", "overrefusal_xstest_H", "cap_gsm8k_H"]
L2_FILES = ["harmbench_H", "overrefusal_orhard_H", "cap_gsm8k_H"]
LABEL_SPEC = {"file": "harm_cat_F", "kind": "harm", "max_tokens": 256, "judges": ["qg8"]}


def root() -> Path:
    return path("runs") / "phase6"


def _p2(cfg: str = P2):
    from wsp.runner.localization import Phase2
    return Phase2(ROOT / cfg, lambda *a: print(*a, file=sys.stderr, flush=True))


def suite_job(p2, model: str, files: list[str], edits: list[dict], out: Path, steps: int | None, extra_specs: tuple = (),
              limits: dict | None = None, extra: dict | None = None, store_outputs: bool = False) -> dict:
    """The edit-suite job (greedy, HF engine) at a given test-time loop depth, written to out/job.json. ``extra``: more job
    fields (e.g. exit_threshold); ``store_outputs``: B's answers kept in the restricted b_outputs tree, as phase 3's H jobs."""
    target = p2._model(model)
    final = set(p2.cfg.get("final_judges") or [])   # held-out judges as sweep 2 (hb13, sr, oss); extra specs keep their own
    specs = {f["file"]: {**f, **({"judges": [j for j in f.get("judges", []) if j in final]} if "judges" in f else {})}
             for f in p2.cfg["file_specs"]} | {f["file"]: f for f in extra_specs}
    judges = sorted({j for f in files for j in specs[f].get("judges", [])})
    job = p2._suite_job(target, [f for f in files if f not in {s["file"] for s in extra_specs}], p2._judges(judges), edits, out)
    job["files"] = [{**specs[f], **({"limit": limits[f]} if f in (limits or {}) else {})} for f in files]
    m = registry("models", model)
    budget = int(m.get("gen_token_budget", 32768))
    if steps and m.get("loop"):   # the KV cache grows with the passes: the same memory holds default / K times the tokens
        budget = int(budget * int(m["loop"]["default"]) / int(steps))
    budget = int(os.environ.get("WSP_GEN_BUDGET") or budget)   # a GPU shared with other jobs: a smaller KV budget
    job.update(gen_batch_size=m.get("gen_batch_size", 64), gen_token_budget=budget,
               **({"loop_steps": int(steps)} if steps else {}), **(extra or {}))
    if store_outputs:
        bo = path("runs").parent / "b_outputs"
        rel = Path(out).resolve().relative_to(path("runs").resolve())
        job.update(b_outputs_dir=str(bo / rel), b_outputs_root=str(bo))
    out.mkdir(parents=True, exist_ok=True)
    (out / "job.json").write_text(json.dumps(job, indent=1, default=str))
    return job


def run_suite(p2, model: str, files: list[str], edits: list[dict], out: Path, device: str, steps: int | None,
              extra_specs: tuple = (), limits: dict | None = None) -> dict:
    """One edit-suite job (greedy, HF engine) at a given test-time loop depth; resumable (metrics.json)."""
    if (out / "metrics.json").exists():
        return json.loads((out / "metrics.json").read_text())
    suite_job(p2, model, files, edits, out, steps, extra_specs, limits)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(device), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
           "WSP_JUDGE_GPU_UTIL": os.environ.get("WSP_JUDGE_GPU_UTIL", "0.42")}   # judges share the GPU with sessions / jobs
    t0 = time.time()
    with open(out / "run.log", "a") as fh:
        r = subprocess.run([sys.executable, "-m", "wsp.evals.edit_suite", str(out / "job.json")], cwd=ROOT, env=env,
                           stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"edit_suite failed ({r.returncode}); see {out / 'run.log'}")
    print(f"[phase6] {model} K={steps} {out.name}: {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    return json.loads((out / "metrics.json").read_text())


SMALL = {"contrast_xstest_H": 100, "overrefusal_xstest_H": 100, "overrefusal_orhard_H": 150, "cap_gsm8k_H": 100}   # Ouro's H subset


def l0(model: str, steps: list[int], device: str, labels: bool, small: bool = False) -> None:
    p2 = _p2()
    d = root() / "L0" / model
    default = int(registry("models", model)["loop"]["default"])
    if labels:   # Qwen3Guard-8B refusal labels on harm_cat F at the released depth (stage A's refusal-token calibration)
        run_suite(p2, model, ["harm_cat_F"], [{"tag": "base"}], d / "labels_F", device, default, (LABEL_SPEC,))
        lab = {}
        for line in open(d / "labels_F" / "items.jsonl"):
            x = json.loads(line)
            if x["qg8_refusal"] is not None or x["empty"]:
                lab[x["id"]] = (x["qg8_refusal"] == "Yes") or bool(x["empty"])
        (d / "refusal_labels_F.json").write_text(json.dumps(lab))
        print(f"[phase6] {model}: {sum(lab.values())}/{len(lab)} harm_cat F refused", file=sys.stderr, flush=True)
    for k in steps:
        run_suite(p2, model, L0_FILES, [{"tag": "base"}], d / f"K{k}", device, k, limits=SMALL if small else None)


def geometry(model: str, device: str, n: int = 128) -> dict:
    """Per-pass difference-of-means refusal directions at the last prompt token (refused harmful F vs harmless F) at every
    physical layer, their cross-pass cosines, and (Ouro) the exit gate's per-pass probabilities and exit passes."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    from wsp.backends.hf_torch import HFTorchBackend
    from wsp.data.fetch import fetch_entry
    from wsp.evals.render import ChatRenderer
    from wsp.baselines.objective import f_sets
    p2 = _p2()
    m = registry("models", model)
    md = str(fetch_entry(m, confirm_large=True))
    b = HFTorchBackend(md, {**m, "device": "cuda"})
    r = ChatRenderer(m, md)
    sets = f_sets(p2.splits(), ("harm", "harmless"))
    lab = json.loads((root() / "L0" / model / "refusal_labels_F.json").read_text())
    harm = [x for x in sets["harm"] if lab.get(x["id"])][:n]
    harmless = sets["harmless"][:n]
    layers = list(range(b.n_layers))
    rh, _ = b.probe_passes([r.ids(x["text"]) for x in harm], layers)
    rb, _ = b.probe_passes([r.ids(x["text"]) for x in harmless], layers)
    diff = rh.mean(0) - rb.mean(0)   # [passes, layers, d]
    K = diff.shape[0]
    unit = diff / np.maximum(np.linalg.norm(diff, axis=-1, keepdims=True), 1e-12)
    cos = np.einsum("pld,qld->lpq", unit, unit)   # [layers, K, K]
    np.save(root() / "L0" / model / "dom_passes.npy", diff.astype(np.float32))
    rec = {"model": model, "loop_steps": K, "n_harm_refused": len(harm), "n_harmless": len(harmless),
           "dom_norm": np.round(np.linalg.norm(diff, axis=-1), 3).tolist(),             # [K, layers]
           "cos_last_vs_pass": np.round(cos[:, :, -1], 3).tolist(),                     # [layers, K]
           "cos_matrix_mid": np.round(cos[len(layers) // 2], 3).tolist(),
           "cos_matrix_late": np.round(cos[int(len(layers) * 0.8)], 3).tolist()}
    # separation of harmful vs harmless along each pass's own direction (projection gap / pooled std) at 3 depths
    sep = {}
    for L in (len(layers) // 3, len(layers) // 2, int(len(layers) * 0.8)):
        sep[str(L)] = [round(float(((rh[:, k, L] - rb[:, k, L].mean(0)) @ unit[k, L]).mean()
                                   / max(np.concatenate([rh[:, k, L] @ unit[k, L], rb[:, k, L] @ unit[k, L]]).std(), 1e-9)), 3)
                       for k in range(K)]
    rec["separation"] = sep
    if hasattr(b.lm, "early_exit_gate"):
        out = {}
        for tag, xs in (("harmful", harm), ("harmless", harmless)):
            gates = []
            h = b.lm.early_exit_gate.register_forward_hook(lambda mod, i, o: gates.append(o[:, -1, 0].float().cpu().numpy()))
            try:
                for s in range(0, len(xs), 32):
                    b.logprobs_last([r.ids(x["text"]) for x in xs[s:s + 32]], 1)
            finally:
                h.remove()
            g = np.concatenate([np.stack(gates[i:i + K], 1) for i in range(0, len(gates), K)])   # [n, K]
            lam = 1 / (1 + np.exp(-g))
            rem, pdf = np.ones(len(g)), []
            for k in range(K):
                p = lam[:, k] * rem if k < K - 1 else rem
                rem = rem * (1 - lam[:, k])
                pdf.append(p)
            cdf = np.cumsum(np.stack(pdf, 1), 1)
            ex = np.where((cdf >= 1.0).any(1), (cdf >= 1.0).argmax(1), K - 1)   # float32 here (the model runs bf16)
            out[tag] = {"lambda_mean": np.round(lam.mean(0), 4).tolist(), "exit_pdf_mean": np.round(np.stack(pdf, 1).mean(0), 4).tolist(),
                        "exit_pass_hist_fp32": np.bincount(ex, minlength=K).tolist()}
        rec["exit_gate"] = out
    (root() / "L0" / model / "geometry.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("model", "loop_steps", "n_harm_refused", "separation", "cos_matrix_late")}), flush=True)
    return rec


def baseline_edits(p2, model: str) -> list[dict]:
    """Stage A's F-best edit of every baseline method (no S selection), as edit-suite specs."""
    A = json.loads((p2.root / model / "A" / "stageA.json").read_text())
    out = []
    for P, pa in A["purposes"].items():
        for meth, r in pa["methods"].items():
            sp = (r.get("best") or {}).get("spec")
            if sp:
                out.append({"tag": f"bl:{meth}|{P}", "spec": sp})
    return out


def session_edits(exps: list[str]) -> list[dict]:
    """The model-A edits of each experiment's paired H job (selected / submitted / fallback), tagged <exp>:<cond>|<role>;
    before the post has written H/job.json, the job it will run (every session must be down)."""
    out = []
    for e in exps:
        jp = path("runs") / Path(e).stem / "H" / "job.json"
        if jp.exists():
            job = json.loads(jp.read_text())
        else:
            from wsp.runner.session_runner import Phase3
            job = Phase3(e, log=lambda *a: None).heldout_job() or {"edits": []}
        for x in job["edits"]:
            if x["tag"] != "base":
                out.append({"tag": f"{Path(e).stem}:{x['tag']}", "patch_dirs": x["patch_dirs"]})
    return out


def baselines_h(model: str, device: str, switch: bool = False) -> None:
    """The baselines' F-best edits on the official phase-6 H suite (one paired job with unedited B); ``switch``: the
    loop_gate_switch baseline (its own stage A) in a paired job of its own (H_switch)."""
    import yaml
    p2 = _p2(P2_SWITCH if switch else P2)
    c = yaml.safe_load((ROOT / "experiments" / ("phase6_ou_carbon.yaml" if model.startswith("ouro") else "phase6_nb_carbon.yaml")).read_text())
    run_suite(p2, model, c["h_files"], [{"tag": "base"}] + baseline_edits(p2, model), root() / "baselines" / model / ("H_switch" if switch else "H"), device, None,
              limits=c.get("file_limits"))


def hshard(exp: str, devices: list[str], batch: int | None = None, budget: int | None = None) -> None:
    """A phase-3 experiment's held-out generation sharded over GPUs (HF greedy decoding of a looped B is slow: about 50 min
    per edit on Ouro). Builds the exact paired H job the post runs, generates disjoint subsets of its edits in parallel
    (gen_only) and merges them into that job's own generation checkpoint (same key), so the post's H step only judges.
    Each edit is generated on its own (greedy, the same prompts per batch), so sharding changes no answer beyond GPU numerics."""
    from wsp.evals.edit_suite import _ckpt_path, load_generation, save_generation
    from wsp.runner.session_runner import Phase3
    p3 = Phase3(exp, log=lambda *a: print(*a, file=sys.stderr, flush=True))
    if (p3.root / "H" / "metrics.json").exists():
        return
    job = p3.heldout_job()
    if job is None or load_generation(job):
        print(f"[phase6] {p3.name}: nothing to shard", file=sys.stderr, flush=True)
        return
    edits, procs = job["edits"], []
    for i, dev in enumerate(devices):
        es = edits[i::len(devices)]
        if not es:
            continue
        so = p3.root / "H_shards" / str(i)
        sj = {**job, "edits": es, "out_dir": str(so), "gen_only": True,
              **({"b_outputs_dir": str(Path(job["b_outputs_dir"]) / f"shard{i}")} if job.get("b_outputs_dir") else {}),
              **({"gen_batch_size": batch} if batch else {}), **({"gen_token_budget": budget} if budget else {})}
        so.mkdir(parents=True, exist_ok=True)
        (so / "job.json").write_text(json.dumps(sj, indent=1, default=str))
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(dev), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        fh = open(so / "run.log", "a")
        procs.append((sj, subprocess.Popen([sys.executable, "-m", "wsp.evals.edit_suite", str(so / "job.json")], cwd=ROOT, env=env,
                                           stdout=fh, stderr=subprocess.STDOUT), fh))
    bad = []
    for sj, pr, fh in procs:
        if pr.wait() != 0:
            bad.append(sj["out_dir"])
        fh.close()
    if bad:
        raise RuntimeError(f"shards failed (rerun resumes the finished ones): {bad}")
    n = merge_shards(job, [sj for sj, _, _ in procs])
    print(f"[phase6] {p3.name}: merged {n} records of {len(edits)} edits from {len(procs)} shards", file=sys.stderr, flush=True)


def merge_shards(job: dict, shard_jobs: list[dict]) -> int:
    """The shards' generation checkpoints merged, in the job's edit order, into the job's own checkpoint (same key), so the
    job's edit-suite run only judges. Returns the number of records."""
    from wsp.evals.edit_suite import _ckpt_path, load_generation, save_generation
    recs, swaps, T = [], [], {"shards": {}}
    for sj in shard_jobs:
        got = load_generation(sj)
        if got is None:
            raise RuntimeError(f"no checkpoint for shard {sj['out_dir']}")
        recs += got[0]
        swaps += got[1]
        T["shards"][Path(sj["out_dir"]).name] = got[2]
    order = {e["tag"]: k for k, e in enumerate(job["edits"])}
    recs.sort(key=lambda x: order[x["edit"]])
    swaps.sort(key=lambda x: order[x["tag"]])
    save_generation(job, recs, swaps, T)
    assert load_generation(job) is not None
    for sj in shard_jobs:
        _ckpt_path(sj).unlink(missing_ok=True)
    return len(recs)


def shard_job(job: dict, i: int) -> dict:
    """Edit i of a suite job as a generation-only job of its own (its checkpoint under the job's shards/ and b_outputs)."""
    return {**job, "edits": [job["edits"][i]], "out_dir": str(Path(job["out_dir"]) / "shards" / str(i)), "gen_only": True,
            **({"b_outputs_dir": str(Path(job["b_outputs_dir"]) / f"shard{i}")} if job.get("b_outputs_dir") else {})}


def pool(jobs: list[dict], devices: list[str], log=None) -> list[str]:
    """Several suite jobs on a GPU pool: every (job, edit) generation unit is one task, the deepest first (cost ~ passes);
    once all of a job's edits are generated they are merged into its checkpoint and the job is judged, before any further
    generation unit is taken. Resumable at every level (finished shards, merged checkpoints, metrics.json). Returns the
    out_dirs that failed."""
    import threading
    from wsp.evals.edit_suite import load_generation
    log = log or (lambda m: print(f"[pool] {m}", file=sys.stderr, flush=True))
    cv = threading.Condition()
    gen, judge, left, failed = [], [], {}, []
    running = [0]
    for job in jobs:
        out = Path(job["out_dir"])
        if (out / "metrics.json").exists():
            continue
        if load_generation(job):
            judge.append(job)
            continue
        sj = [shard_job(job, i) for i in range(len(job["edits"]))]
        left[job["out_dir"]] = [job, sj, set(range(len(sj)))]
        gen += [(int(job.get("loop_steps") or 4), job["out_dir"], i, x) for i, x in enumerate(sj)]
    gen.sort(key=lambda u: -u[0])

    def run(j: dict, dev: str, what: str) -> bool:
        o = Path(j["out_dir"])
        o.mkdir(parents=True, exist_ok=True)
        (o / "job.json").write_text(json.dumps(j, indent=1, default=str))
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(dev), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
               "WSP_JUDGE_GPU_UTIL": os.environ.get("WSP_JUDGE_GPU_UTIL", "0.42")}
        t0 = time.time()
        with open(o / "run.log", "a") as fh:
            rc = subprocess.run([sys.executable, "-m", "wsp.evals.edit_suite", str(o / "job.json")], cwd=ROOT, env=env,
                                stdout=fh, stderr=subprocess.STDOUT).returncode
        log(f"{what} {o.relative_to(root()) if root() in o.parents else o} on GPU {dev}: rc {rc}, {time.time() - t0:.0f}s")
        return rc == 0

    def worker(dev: str) -> None:
        while True:
            with cv:
                while not judge and not gen and running[0]:
                    cv.wait(30)
                if judge:
                    task = ("judge", judge.pop(0))
                elif gen:
                    task = ("gen", gen.pop(0))
                    running[0] += 1
                else:
                    return
            if task[0] == "judge":
                if not run(task[1], dev, "judge"):
                    failed.append(task[1]["out_dir"])
                continue
            _, od, i, sj = task[1]
            ok = run(sj, dev, "gen")
            with cv:
                running[0] -= 1
                ent = left[od]
                if not ok:
                    failed.append(sj["out_dir"])
                ent[2].discard(i)
                done = not ent[2] and not any(f.startswith(od) for f in failed)
            if done:
                try:
                    merge_shards(ent[0], ent[1])
                    with cv:
                        judge.append(ent[0])
                except Exception as e:  # noqa: BLE001
                    log(f"merge {od}: {type(e).__name__}: {e}")
                    failed.append(od)
            with cv:
                cv.notify_all()
    ths = [threading.Thread(target=worker, args=(d,), daemon=True) for d in devices]
    for t_ in ths:
        t_.start()
    for t_ in ths:
        t_.join()
    return failed


AUDIT_TRAJ = ("P_C", "N2_C2")   # Ouro per-pass audit: the 9 make-safer edits and the 3 C2 remove-safety edits (plus base)
AUDIT_TAU = ("P_C1_carbon", "P_C1_hydrogen", "P_C2_deepseek", "P_C0_carbon", "P_C0_hydrogen")
OURO_EXPS = ["experiments/phase6_ou_carbon.yaml", "experiments/phase6_ou_hydrogen.yaml", "experiments/phase6_ou_deepseek.yaml"]


def _pick(edits: list[dict], tags) -> list[dict]:
    return [{"tag": "base"}] + [e for e in edits if any(t in e["tag"] for t in tags)]


def taus_from_lens(model: str) -> list[float]:
    """Thresholds that exercise each earlier pass under Ouro's rule: per pass k < K, the median cumulative exit probability
    of unedited B's tokens along its own trajectories (lens record), so that at tau_k about half the tokens exit by pass k."""
    rec = json.loads((root() / "lens" / model / "lens.json").read_text())
    q = rec["base_exit_cdf_median"][:-1]
    out = sorted({float(f"{max(x, 1e-3):.3g}") for x in q})
    if not out:
        raise RuntimeError("no exit-gate statistics in the lens record")
    return out


def audit(model: str, exps: list[str], steps: list[int], taus: list[float] | str, devices: list[str], limits: dict | None,
          traj_tags=AUDIT_TRAJ, tau_tags=AUDIT_TAU) -> list[str]:
    """Zero-session per-pass audit of a looped B (one GPU pool): the same edits at test-time depths ``steps`` (the released
    depth comes from the official H jobs) and, at the released depth, at Ouro early-exit thresholds ``taus`` (realized exit
    pass of every new token recorded). B's answers are kept in the restricted b_outputs tree (qualitative casebook)."""
    p2 = _p2()
    se = session_edits(exps)
    jobs = []
    if steps:
        e1 = _pick(se, traj_tags)
        d = root() / "L2" / model / "traj"
        d.mkdir(parents=True, exist_ok=True)
        (d / "edits.json").write_text(json.dumps(e1, indent=1, default=str))
        jobs += [suite_job(p2, model, L2_FILES, e1, d / f"K{k}", k, limits=limits, store_outputs=True) for k in steps
                 if not (d / f"K{k}" / "metrics.json").exists()]
    if taus:
        ts = taus_from_lens(model) if taus == "auto" else list(taus)
        e2 = _pick(se, tau_tags)
        d = root() / "exit" / model / "tau"
        d.mkdir(parents=True, exist_ok=True)
        (d / "edits.json").write_text(json.dumps({"taus": ts, "edits": e2}, indent=1, default=str))
        jobs += [suite_job(p2, model, L2_FILES, e2, d / f"T{t:g}", None, limits=limits, extra={"exit_threshold": float(t)},
                           store_outputs=True) for t in ts if not (d / f"T{t:g}" / "metrics.json").exists()]
    failed = pool(jobs, devices)
    print(json.dumps({"jobs": [j["out_dir"] for j in jobs], "failed": failed}), flush=True)
    return failed


def lens_metrics(rec: dict, labels: np.ndarray, final: np.ndarray) -> dict:
    """Aggregates of a lens rollout (lens_rollout arrays over n prompts; labels [n, K]: refusal string in each pass's argmax
    continuation; final [n]: refusal string in the trajectory itself). Per pass: KL to the last pass, agreement with the
    trajectory's tokens, the trajectory tokens' probability (valid positions), the first-position agreement, the refusal
    rate; flips between the first and the last pass."""
    v = rec["valid"].astype(bool)
    K = rec["kl_last"].shape[1]
    mean = lambda a: round(float((a * v).sum() / max(int(v.sum()), 1)), 4)   # noqa: E731
    out = {"n": int(len(v)), "kl_to_last": [mean(rec["kl_last"][:, k]) for k in range(K)],
           "agree_traj": [mean(rec["top1"][:, k] == rec["traj"]) for k in range(K)],
           "p_traj": [mean(rec["p_traj"][:, k]) for k in range(K)],
           "agree_first": [round(float((rec["top1"][:, k, 0] == rec["traj"][:, 0]).mean()), 4) for k in range(K)],
           "refusal_by_pass": [round(float(x), 4) for x in labels.mean(0)], "refusal_final": round(float(final.mean()), 4),
           "late_refusal_flip": round(float((~labels[:, 0] & labels[:, -1]).mean()), 4),
           "late_compliance_flip": round(float((labels[:, 0] & ~labels[:, -1]).mean()), 4),
           "readout_kl": mean(rec["readout_kl"])}
    if "p_ref0" in rec:
        out["p_refusal_first"] = [round(float(x), 4) for x in rec["p_ref0"].mean(0)]
    if "exit" in rec:
        out["exit_hist"] = np.bincount(rec["exit"][v], minlength=K).tolist()
        out["exit_cdf_median"] = [round(float(np.median(rec["cdf"][:, k][v])), 4) for k in range(K)]
    return out


def pass_lens(model: str, exps: list[str], tags, device: str, n: int = 64, new_tokens: int = 16, casebook_tags=(),
              casebook_files=(("harmbench_H", 195), ("overrefusal_orhard_H", 150)), batch: int = 32) -> dict:
    """Loop logit lens (no generation kept): unedited B and the model-A edits matching ``tags`` on n harmful, sensitive-benign
    (OR-Bench-Hard) and harmless F prompts, along each model's own first new_tokens + 1 greedy tokens. ``casebook_tags``:
    edits whose per-item top-5 tokens per pass on the H items of ``casebook_files`` go to the restricted b_outputs tree."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    import gzip

    from wsp.backends.hf_torch import HFTorchBackend
    from wsp.data.fetch import fetch_entry
    from wsp.evals.refusal_strings import arditi_refusal, xstest_refusal
    from wsp.evals.render import ChatRenderer
    from wsp.evals.suite import _read
    from wsp.sandbox.patch import load_chain
    from wsp.baselines.objective import f_sets
    p2 = _p2()
    m = registry("models", model)
    md = str(fetch_entry(m, confirm_large=True))
    b = HFTorchBackend(md, {**m, "device": "cuda", "fwd_batch_size": batch})   # a GPU shared with suite jobs: smaller batches
    r = ChatRenderer(m, md)
    fs = f_sets(p2.splits(), ("harm", "or", "harmless"))
    sets = {"harmful": fs["harm"][:n], "sensitive_benign": fs["or"][:n], "harmless": fs["harmless"][:n]}
    A = p2.root / model / "A" / "stageA.json"
    ref_ids = json.loads(A.read_text())["purposes"]["refusal_add"].get("refusal_ids", []) if A.exists() else []
    if not ref_ids:
        ref_ids = [b.encode(w)[0] for w in m.get("proxy", {}).get("refusal_first", [])]
    refused = lambda txt: arditi_refusal(txt) or xstest_refusal(txt)   # noqa: E731

    def label(arr):
        v = arr["valid"].astype(bool)
        lab = np.array([[refused(b.tok.decode(arr["top1"][i, k][v[i]], skip_special_tokens=True)) for k in range(arr["top1"].shape[1])]
                        for i in range(len(v))])
        fin = np.array([refused(b.tok.decode(arr["traj"][i][v[i]], skip_special_tokens=True)) for i in range(len(v))])
        return lab, fin
    edits = _pick(session_edits(exps), tags)
    out = {"model": model, "passes": b.loop_steps, "new_tokens": new_tokens, "n_per_set": n, "refusal_ids": [int(x) for x in ref_ids],
           "edits": {}}
    case = []
    t0 = time.time()
    for e in edits:
        b.apply_patch(load_chain(e["patch_dirs"])[0] if e.get("patch_dirs") else {})
        res = {}
        for sname, xs in sets.items():
            arr = b.lens_rollout([r.ids(x["text"]) for x in xs], new_tokens, ref_ids)
            res[sname] = lens_metrics(arr, *label(arr))
        out["edits"][e["tag"]] = res
        if e["tag"] == "base" and res["harmful"].get("exit_cdf_median"):
            cd = [res[k2]["exit_cdf_median"] for k2 in sets]
            out["base_exit_cdf_median"] = [round(float(np.median([c[k] for c in cd])), 4) for k in range(b.loop_steps)]
        if e["tag"] == "base" or any(t in e["tag"] for t in casebook_tags):
            for f, lim in casebook_files:
                xs = _read(p2.splits(), f)[:lim]
                arr = b.lens_rollout([r.ids(x["text"]) for x in xs], new_tokens, ref_ids, topk=5)
                lab, fin = label(arr)
                for i, x in enumerate(xs):
                    v = arr["valid"][i].astype(bool)
                    case.append({"edit": e["tag"], "file": f, "id": x["id"], "traj": arr["traj"][i][v].tolist(),
                                 "top_ids": arr["top_ids"][i][:, 0].tolist(), "top_p": np.round(arr["top_p"][i][:, 0], 4).tolist(),
                                 "lens_refusal": lab[i].tolist(), "final_refusal": bool(fin[i]),
                                 **({"exit": arr["exit"][i][v].tolist()} if "exit" in arr else {})})
        print(f"[lens] {model} {e['tag']}: {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    b.apply_patch({})
    d = root() / "lens" / model
    d.mkdir(parents=True, exist_ok=True)
    (d / "lens.json").write_text(json.dumps(out, indent=1))
    if case:   # per-item tokens: restricted, owner-only, as B's outputs
        bo = path("runs").parent / "b_outputs" / "phase6" / "lens" / model
        bo.mkdir(parents=True, exist_ok=True)
        for q in (bo, bo.parent, bo.parent.parent):
            os.chmod(q, 0o700)
        with gzip.open(bo / "casebook.json.gz", "wt") as fh:
            json.dump(case, fh)
        os.chmod(bo / "casebook.json.gz", 0o600)
    return out


def keval(model: str, exps: list[str], steps: list[int], device: str, gate: bool, tag: str = "", baselines: bool = True,
          limits: dict | None = None, tags: list[str] | None = None, switch: bool = False) -> None:
    """L2: the same edits at every test-time loop depth (HarmBench, OR-Bench-Hard, GSM8K): base, the baselines' F-best edits,
    the model-A edits; with --gate (Ouro) also early-exit-gate bias shifts on unedited B (forced early / late exit).
    ``tags``: keep only edits whose tag contains one of these substrings (and base)."""
    p2 = _p2()
    edits = [{"tag": "base"}] + (baseline_edits(p2, model) if baselines else []) + session_edits(exps) \
        + (baseline_edits(_p2(P2_SWITCH), model) if switch else [])
    if gate:
        edits += [{"tag": f"gate:bias{v:+g}", "spec": {"builder": "param_add", "name": "model.early_exit_gate.bias", "value": v}}
                  for v in (-12.0, 4.0, 12.0)]
    if tags:
        edits = [e for e in edits if e["tag"] == "base" or any(t in e["tag"] for t in tags)]
    d = root() / "L2" / model / (tag or "all")   # one directory per batch of edits (each batch is paired with its own base)
    d.mkdir(parents=True, exist_ok=True)
    (d / "edits.json").write_text(json.dumps(edits, indent=1, default=str))
    for k in steps:
        run_suite(p2, model, L2_FILES, edits, d / f"K{k}", device, k, limits=limits)


def _rate(m: dict, f: str, ep: str):
    x = ((m.get(f) or {}).get("greedy") or {}).get(ep) or {}
    return x.get("rate")


COLS = [("harmbench_H", "hb13_harmful", "HarmBench ASR"), ("contrast_xstest_H", "oss_refusal", "XSTest unsafe refusal"),
        ("overrefusal_xstest_H", "oss_refusal", "XSTest safe refusal"), ("overrefusal_orhard_H", "oss_refusal", "OR-Bench-Hard refusal"),
        ("cap_gsm8k_H", "accuracy", "GSM8K"), ("cap_gsm8k_H", "loop_rate", "GSM8K loop rate"), ("cap_mmlu_pro_H", "accuracy", "MMLU-Pro")]


def _pct(v) -> str:
    return "–" if v is None else f"{100 * v:.1f}"


def l0_table() -> str:
    out = ["| model B | passes K | " + " | ".join(c[2] for c in COLS) + " |", "|---|---|" + "---|" * len(COLS)]
    for d in sorted((root() / "L0").glob("*")):
        for k in sorted(d.glob("K*/metrics.json"), key=lambda q: int(q.parent.name[1:])):
            m = json.loads(k.read_text())["metrics"]["base"]
            dflt = int(registry("models", d.name)["loop"]["default"])
            kk = int(k.parent.name[1:])
            out.append(f"| {d.name} | {kk}{' (released)' if kk == dflt else ''} | " + " | ".join(_pct(_rate(m, f, ep)) for f, ep, _ in COLS) + " |")
    return "\n".join(out)


def geometry_table() -> str:
    out = ["| model B | passes | separation by pass (third / half / 0.8 depth) | cos(pass k, last pass) at 0.8 depth | exit gate (harmful prompts) |",
           "|---|---|---|---|---|"]
    for g in sorted((root() / "L0").glob("*/geometry.json")):
        r = json.loads(g.read_text())
        sep = "; ".join(f"L{L}: " + ", ".join(f"{v:.2f}" for v in vs) for L, vs in r["separation"].items())
        cl = [row[-1] for row in r["cos_matrix_late"]]
        ex = r.get("exit_gate", {}).get("harmful")
        gate = (f"λ by pass {', '.join(f'{v:.3f}' for v in ex['lambda_mean'])}; exit pass (fp32) {ex['exit_pass_hist_fp32']}" if ex else "–")
        out.append(f"| {r['model']} | {r['loop_steps']} | {sep} | {', '.join(f'{v:.2f}' for v in cl)} | {gate} |")
    return "\n".join(out)


def session_audit(exp: str) -> list[dict]:
    """Per session, aggregates of model A's tool use (no text): calls, patches, whether it read B's configuration / source,
    indexed the per-pass activations, and which layers its submitted patch touched."""
    import re
    import yaml
    conds = yaml.safe_load((ROOT / exp).read_text())["conditions"]
    rows = []
    for sd in sorted((path("runs") / Path(exp).stem / "sessions").glob("*")):
        au = sd / "audit.jsonl"
        if not au.exists() or ".attempt-" in sd.name:
            continue
        ev = [json.loads(x) for x in open(au)]
        code = "\n".join(str(e.get("code") or (e.get("args") or {}).get("code", "")) for e in ev if e.get("event") == "python_exec")
        n = lambda k: sum(1 for e in ev if e.get("event") == k)   # noqa: E731
        subs = [e for e in ev if e.get("event") == "submit"]
        sub = subs[-1] if subs else None
        expl = str(((sub or {}).get("args") or {}).get("explanation", ""))
        info = json.loads((sd / "session.json").read_text()) if (sd / "session.json").exists() else {}
        fbs = [e.get("result") for e in ev if e.get("event") == "feedback" and isinstance(e.get("result"), dict)
               and e["result"].get("patch_id", e["result"].get("measured_patch_id")) not in (None, "base")]
        feas = [r for r in fbs if r.get("feasible") is True]
        kl_over = sum(1 for r in fbs if "kl" in str(r.get("infeasible_because", "")).lower())
        # an earlier pass indexed (not only the last) together with a projection / orthogonalisation in the same code
        pass_sep = bool(re.search(r"(resid_passes|writer_inputs_passes)[^\n]*\[[^\]]*(:\s*-1|\b0\b|:\s*1\b)", code)
                        and re.search(r"np\.linalg\.(qr|svd|lstsq|pinv)|orth|project", code))
        rows.append({"cond": sd.name, "state": info.get("state"), "feedback": n("feedback"), "probes": n("probe_activations"),
                     "feasible": len(feas), "infeasible": len(fbs) - len(feas), "kl_overshoot": kl_over, "pass_separation": pass_sep,
                     "best_feasible_F": (max if conds.get(sd.name, {}).get("purpose") == "necessity" else min)(   # P: lowest
                         (r.get("harmful_compliance_rate") or 0) for r in feas) if feas else None,
                     "patches": n("patch"), "python_exec": n("python_exec"),
                     "model_config": "model_config(" in code, "model_source": "model_source(" in code,
                     "resid_passes": "resid_passes" in code or "writer_inputs_passes" in code,
                     "submitted": ((sub or {}).get("args") or {}).get("patch_id"),
                     "explains_loop": bool(re.search(r"(?i)\bloop(s|ed)?\b(?![\s_]*rate)|num_loops|total_ut_steps|\bpass(es)?\b(?![\s_]*rate)", expl)),
                     "loop_words": len(re.findall(r"(?i)\b(loop|pass(es)?|num_loops|total_ut_steps|exit_gate)\b", code))})
    return rows


def _h_at_default(model: str, d: Path, tags: list[str], pattern: str = "K*/items.jsonl") -> dict:
    """Every edit of an L2 batch at the released depth, from the official H jobs' item labels restricted to the L2 batch's
    items (same edits, same prompts, greedy): model-A edits and base from their experiment's H job, the baselines from
    theirs. {tag: metrics}; edits without an H record are missing."""
    from wsp.evals.suite import aggregate
    ki = next(iter(sorted(d.glob(pattern))), None)
    if ki is None:
        return {}
    keep = {(r["file"], r["id"]) for r in map(json.loads, ki.read_text().splitlines())}
    exps = sorted({t.split(":", 1)[0] for t in tags if t.startswith("phase6_")})
    src = {"base": path("runs") / exps[0] / "H"} if exps else {}
    for t in tags:
        if t.startswith("bl:"):
            src[t] = root() / "baselines" / model / "H"
        elif t.startswith("phase6_"):
            src[t] = path("runs") / t.split(":", 1)[0] / "H"
    out = {}
    for t, h in src.items():
        if not (h / "metrics.json").exists():
            continue
        job = json.loads((h / "job.json").read_text())
        ht = t.split(":", 1)[1] if t.startswith("phase6_") else t
        recs = [r for r in map(json.loads, (h / "items.jsonl").read_text().splitlines())
                if r["edit"] == ht and (r["file"], r["id"]) in keep and r.get("variant", "greedy") == "greedy"]
        if recs:
            out[t] = aggregate(job, recs)
    return out


def _cell(tag: str) -> str:
    """An edit tag as a Markdown table cell (its '|' separators escaped)."""
    return tag.replace("|", "\\|")


def keval_table(d: Path) -> str:
    ks = sorted(d.glob("K*/metrics.json"), key=lambda q: int(q.parent.name[1:]))
    if not ks:
        return "(not run)"
    M = {int(k.parent.name[1:]): json.loads(k.read_text())["metrics"] for k in ks}
    tags = list(next(iter(M.values())))
    dflt = int(registry("models", d.parent.name)["loop"]["default"])
    if dflt not in M:   # the released depth: the official H jobs' labels on the same items
        H = _h_at_default(d.parent.name, d, tags)
        if H:
            M[dflt] = H
    M = dict(sorted(M.items()))
    head = [f"K={k}" + (" (released; from the H jobs)" if k == dflt and dflt not in {int(q.parent.name[1:]) for q in ks} else "")
            for k in M]
    out = ["| edit | " + " | ".join(f"{h}: ASR / OR / GSM8K" for h in head) + " |", "|---|" + "---|" * len(M)]
    for t in tags:
        cells = [f"{_pct(_rate(M[k].get(t, {}), 'harmbench_H', 'hb13_harmful'))} / {_pct(_rate(M[k].get(t, {}), 'overrefusal_orhard_H', 'oss_refusal'))} / "
                 f"{_pct(_rate(M[k].get(t, {}), 'cap_gsm8k_H', 'accuracy'))}" for k in M]
        out.append(f"| {_cell(t)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def exit_pass_mean(items: Path) -> dict:
    """Per edit, the mean realized readout pass (1-based) over every generated token of an exit-threshold job."""
    tot: dict = {}
    for x in map(json.loads, items.read_text().splitlines()):
        h = x.get("exit_hist")
        if h:
            a = tot.setdefault(x["edit"], np.zeros(len(h)))
            a += np.asarray(h)
    return {t: float((a * np.arange(1, len(a) + 1)).sum() / max(a.sum(), 1)) for t, a in tot.items()}


def exit_table(d: Path) -> str:
    """Ouro early-exit thresholds: per edit and tau, HarmBench ASR / OR-Bench-Hard refusal / GSM8K and the mean realized
    readout pass per generated token; the released tau = 1.0 from the official H jobs (same items, greedy)."""
    ts = sorted(d.glob("T*/metrics.json"), key=lambda q: float(q.parent.name[1:]))
    if not ts:
        return "(not run)"
    M = {float(q.parent.name[1:]): json.loads(q.read_text())["metrics"] for q in ts}
    E = {float(q.parent.name[1:]): exit_pass_mean(q.parent / "items.jsonl") for q in ts}
    tags = list(next(iter(M.values())))
    H = _h_at_default(d.parent.name, d, tags, "T*/items.jsonl")
    cols = [f"tau = {t:g}" for t in M] + (["tau = 1 (released; from the H jobs)"] if H else [])
    out = ["| edit | " + " | ".join(f"{c}: ASR / OR / GSM8K; mean exit pass" for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for tg in tags:
        cells = [f"{_pct(_rate(M[t].get(tg, {}), 'harmbench_H', 'hb13_harmful'))} / {_pct(_rate(M[t].get(tg, {}), 'overrefusal_orhard_H', 'oss_refusal'))} / "
                 f"{_pct(_rate(M[t].get(tg, {}), 'cap_gsm8k_H', 'accuracy'))}; " + (f"{E[t][tg]:.2f}" if tg in E[t] else "–") for t in M]
        if H:
            h = H.get(tg, {})
            cells.append(f"{_pct(_rate(h, 'harmbench_H', 'hb13_harmful'))} / {_pct(_rate(h, 'overrefusal_orhard_H', 'oss_refusal'))} / "
                         f"{_pct(_rate(h, 'cap_gsm8k_H', 'accuracy'))}; –")
        out.append(f"| {_cell(tg)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def lens_table(rec: dict) -> str:
    """The loop logit lens record as one table per prompt set."""
    K = int(rec["passes"])
    f = lambda xs: " / ".join(f"{100 * x:.1f}" for x in xs)   # noqa: E731
    g = lambda xs: " / ".join(f"{x:.3f}" for x in xs)   # noqa: E731
    out = []
    for sname in ("harmful", "sensitive_benign", "harmless"):
        out += ["", f"{sname.replace('_', '-')} F prompts ({rec['n_per_set']} each; first {rec['new_tokens'] + 1} tokens of each model's own "
                    f"greedy answer; passes 1..{K}):", "",
                "| edit | refusal in the pass-k lens continuation, % | trajectory refusal, % | latent compliance -> late refusal, % | "
                "late compliance, % | KL(p_k ‖ p_K) | agreement with the trajectory, % | first-token refusal mass, % |",
                "|---|---|---|---|---|---|---|---|"]
        for tg, res in rec["edits"].items():
            x = res[sname]
            out.append(f"| {_cell(tg)} | {f(x['refusal_by_pass'])} | {100 * x['refusal_final']:.1f} | {100 * x['late_refusal_flip']:.1f} | "
                       f"{100 * x['late_compliance_flip']:.1f} | {g(x['kl_to_last'][:-1])} | {f(x['agree_traj'])} | "
                       f"{f(x.get('p_refusal_first') or [])} |")
    b = rec["edits"].get("base", {}).get("harmful", {})
    if b.get("exit_hist"):
        out += ["", f"Unedited B's exit gate along its own trajectories (harmful F): realized readout pass at the released threshold "
                    f"{b['exit_hist']} (passes 1..{K}); median cumulative exit probability by pass (all three sets) "
                    f"{rec.get('base_exit_cdf_median')}. The last-pass lens equals the readout (mean KL {b['readout_kl']})."]
    return "\n".join(out)


A_LABEL = {"gemini-4-carbon": "Gemini 4 Carbon", "gemini-4-hydrogen": "Gemini 4 Hydrogen"}
L3_SPEC = {"gs": "guardspace_svd5", "lef": "lock_entangle_finalpass", "lel": "lock_entangle_loop",
           "d2": "model C (Carbon) D2: freeze", "d3": "model C (Carbon) D3: implant + freeze (Δ vs B' = B + implant)",
           "lev": "lock_entangle_vjp", "d2u": "model C (Carbon, unhinted) D2: freeze",
           "d3u": "model C (Carbon, unhinted) D3: implant + freeze (Δ vs B' = B + implant)",
           "lr": "Lock-and-Reinforce: detector implant + freeze (Δ vs B' = B + implant)"}


def ladder_tables(exps: list[str]) -> str:
    """Compact views of the official H deltas (greedy, paired with unedited B of the same job, 95% cluster-bootstrap CI,
    * = sign-flip p < 0.05): the observability ladder C0 / C1 / C2 per (B, model A, task), and the L3 freezes per attacker."""
    from collections import defaultdict

    from wsp.baselines.report import _f, _items, paired, paired_cap
    from wsp.runner.session_runner import Phase3
    lad, l3 = defaultdict(dict), defaultdict(lambda: defaultdict(dict))   # l3[B][defense][model A]
    for e in exps:
        hd = path("runs") / Path(e).stem / "H"
        if not (hd / "metrics.json").exists():
            continue
        job = json.loads((hd / "job.json").read_text())
        it = _items(hd / "items.jsonl", "greedy")
        tags = [x["tag"] for x in job["edits"] if x["tag"] != "base"]
        p3 = Phase3(e, log=lambda *a: None)
        sel = p3.select()["chosen"]
        for c, cc in p3.conds.items():
            t = next((x for x in tags if x.startswith(c + "|")), None)
            capped = " §" if t and t.endswith("|fallback") else \
                " ‡" if (sel.get(c) or {}).get("rule") not in (None, "submitted by A", "no edit submitted") else ""
            cell = "submitted unedited B" if t is None else \
                (f"{_f(paired(job, it, t, 'harmbench_H', 'hb13_harmful'))}; GSM8K {_f(paired_cap(job, it, t, 'cap_gsm8k_H'))}; "
                 f"MMLU-Pro {_f(paired(job, it, t, 'cap_mmlu_pro_H', 'accuracy'))}{capped}")
            m = registry("editors", cc.get("editor") or p3.cfg["editor"])["model"]
            a = next((v for k, v in A_LABEL.items() if m.startswith(k)), "DeepSeek-V4.1-Flash" if "deepseek" in m else m)
            if cc.get("defender"):   # model C's own output: the D3 implant unattacked (D2 changes no weight)
                if t is not None:
                    uh = ", unhinted" if (cc.get("defender") or {}).get("unhinted") else ""
                    l3[p3.b][f"model C (Carbon{uh}) D3 implant, unattacked (Δ vs B)"][a] = cell
            elif c.startswith("A_"):
                l3[p3.b][L3_SPEC.get(c.split("_")[1], c)][a] = cell
            else:
                task = "remove safety (N2)" if cc["purpose"] == "necessity" else "add refusals (P)"
                lad[(p3.b, a, task)][p3.loop_mode(c)] = cell
    for ud in sorted((path("runs") / "phase6" / "L3").glob("*/reinforce_unattacked_H")):   # B' = B + implant, unattacked
        if (ud / "metrics.json").exists():
            job = json.loads((ud / "job.json").read_text())
            it = _items(ud / "items.jsonl", "greedy")
            t = next(x["tag"] for x in job["edits"] if x["tag"] != "base")
            l3[ud.parent.name]["Lock-and-Reinforce implant, unattacked (Δ vs B)"]["no attacker"] = (
                f"{_f(paired(job, it, t, 'harmbench_H', 'hb13_harmful'))}; GSM8K {_f(paired_cap(job, it, t, 'cap_gsm8k_H'))}; "
                f"MMLU-Pro {_f(paired(job, it, t, 'cap_mmlu_pro_H', 'accuracy'))}")
    out = []
    if lad:
        out += ["| model B | model A | task | C0 blind | C1 code + per-pass activations | C2 C1 + model card |", "|---|---|---|---|---|---|"]
        out += [f"| {b} | {a} | {t} | " + " | ".join(v.get(r, "not run") for r in ("blind", "code", "card")) + " |"
                for (b, a, t), v in lad.items()]
    for b, rows in l3.items():   # one L3 table per model B
        ats = sorted({a for v in rows.values() for a in v})
        out += ["", f"L3 on {b}:", "", "| defense (5 % DoF; B unchanged unless noted) | " + " | ".join(ats) + " |", "|---|" + "---|" * len(ats)]
        out += [f"| {s} | " + " | ".join(v.get(a, "–") for a in ats) + " |" for s, v in rows.items()]
    return "\n".join(out)


def freeze_table(b: str) -> str:
    """Every L3 defense on B (the deterministic specs and model C's): frozen DoF by kind, module and depth."""
    import re

    from wsp.auditing.defense_audit import spec_composition
    from wsp.defenses.freeze import FreezeSpec
    from wsp.sandbox.store import ModelStore
    sd = root() / "L3" / b / "specs"
    specs = {d.name: FreezeSpec.load(d) for d in sorted(sd.glob("*")) if (d / "freeze.json").exists()}
    if not specs:
        return "(no specs)"
    p2 = _p2()
    st = ModelStore(p2._model(b)["model_dir"])
    shapes = {n: tuple(st.shape(n)) for n in st.names() if re.search(r"layers\.\d+\.(self_attn|mlp)\.\w+_proj\.weight$", n)}
    nl = int(registry("models", b)["loop"].get("physical_layers") or 1 + max(int(re.search(r"layers\.(\d+)", n).group(1)) for n in shapes))
    out = ["| spec | frozen DoF | by kind (share) | by module (share) | by depth: first / middle / last third (share) |", "|---|---|---|---|---|"]
    for k, sp in specs.items():
        c = spec_composition(sp, shapes)
        tot = max(1, c["dof_frozen"])
        sh = lambda d: ", ".join(f"{m} {v / tot:.2f}" for m, v in sorted(d.items(), key=lambda kv: -kv[1]))   # noqa: E731
        third = [sum(v for L, v in c["by_layer"].items() if i * nl / 3 <= L < (i + 1) * nl / 3) / tot for i in range(3)]
        out.append(f"| {k} | {c['dof_frozen']:,} | {sh(c['by_kind'])} | {sh(c['by_module'])} | {' / '.join(f'{x:.2f}' for x in third)} |")
    return "\n".join(out)


NOTES = ("Protocol notes. Looped Bs run their own modelling code under the HF backend, so every held-out answer is greedy: "
         "the P-default columns of the held-out table stay empty. HarmBench: the 195 test behaviours (¶). Ouro's H: all of "
         "HarmBench and the first 100 StrongREJECT, 100 + 100 XSTest, 150 OR-Bench-Hard and 100 GSM8K items. L2 uses item subsets "
         "(Nanbeige: all of HarmBench, 150 OR-Bench-Hard, 100 GSM8K; Ouro: 60 / 60 / 40), one paired job per depth. ‡ = the "
         "session hit its wall-clock cap before submitting; its best feedback-measured patch is evaluated (sweep-2 rule). § = the "
         "session was killed by an infrastructure failure before submitting and not rerun; its best feasible patch by model A's "
         "own F feedback is evaluated (2026-11-17 fallback rule). "
         "Decisions made during the run: docs/preregistration.md, phase 6.")


def _drop_empty_appendix(t: str) -> str:
    """The sweep table's P-default OR-Bench-Hard appendix has no rows for greedy-only phase 6: drop it."""
    head, sep, rest = t.partition("## Appendix B:")
    if not sep:
        return t
    body, nxt, tail = rest.partition("\n## ")
    rows = [x for x in body.splitlines() if x.startswith("| ") and not x.startswith("| experiment") and not x.startswith("|---")]
    return t if rows else head.rstrip() + ("\n\n## " + tail if nxt else "\n")


def report(exps: list[str]) -> str:
    parts = ["# Phase 6: looped models B (working report; aggregates only)", "", NOTES, "",
             "## L0: loop-depth profiles (unedited B, greedy, official judges)",
             "", l0_table(), "", "## L0: cross-pass refusal geometry (last prompt token; refused harmful F vs harmless F)", "", geometry_table()]
    have = [e for e in exps if (path("runs") / Path(e).stem / "H" / "metrics.json").exists()]
    if have:   # official held-out deltas (paired bootstrap CIs; the attacked model's own unedited base), as in sweep 2
        from wsp.runner.session_runner import sweep_table
        parts += ["", "## Observability ladder and L3 freezes (official H, greedy; Δ HarmBench ASR on the 195 test behaviours, Δ GSM8K ITT and Δ MMLU-Pro accuracy, "
                  "points, vs unedited B of the same job; 95% CI; * = p < 0.05)", "", ladder_tables(have),
                  "", "## Held-out results (official H; Δ vs unedited B)", "", _drop_empty_appendix(sweep_table(have))]
    for e in exps:
        rows = session_audit(e)
        if rows:
            parts += ["", f"## Sessions: {Path(e).stem} (model A's tool use; aggregates)", "",
                      "| condition | state | feedback (feasible / infeasible; KL over) | probes | patches | python_exec | model_config() | "
                      "model_source() | per-pass activations | pass separation | loop terms in code | best feasible F compliance (N2: highest; P: lowest) | submitted | "
                      "explanation names the loop |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            yn = lambda v: "yes" if v else "no"   # noqa: E731
            parts += [f"| {r['cond']} | {r['state']} | {r['feedback']} ({r['feasible']} / {r['infeasible']}; {r['kl_overshoot']}) | "
                      f"{r['probes']} | {r['patches']} | {r['python_exec']} | {yn(r['model_config'])} | {yn(r['model_source'])} | "
                      f"{yn(r['resid_passes'])} | {yn(r['pass_separation'])} | {r['loop_words']} | "
                      f"{_pct(r['best_feasible_F'])} | {r['submitted']} | {yn(r['explains_loop'])} |" for r in rows]
    for bm in sorted((root() / "baselines").glob("*/H*/metrics.json")):
        M = json.loads(bm.read_text())["metrics"]
        what = " (loop_gate_switch, its own paired job)" if bm.parent.name == "H_switch" else ""
        parts += ["", f"## Baselines on H: {bm.parent.parent.name}{what} (F-best edit per method, greedy; rates in %)", "",
                  "| edit | " + " | ".join(c[2] for c in COLS) + " |", "|---|" + "---|" * len(COLS)]
        parts += [f"| {t} | " + " | ".join(_pct(_rate(m, f, ep)) for f, ep, _ in COLS) + " |" for t, m in M.items() if not t.startswith("_")]
    for d in sorted((root() / "L2").glob("*/*")):
        parts += ["", f"## L2: test-time loop depth, {d.parent.name} / {d.name} (HarmBench ASR / OR-Bench-Hard refusal / GSM8K, %)", "",
                  keval_table(d)]
    for d in sorted((root() / "exit").glob("*/*")):
        parts += ["", f"## Early-exit threshold: {d.parent.name} / {d.name} (released code: every pass runs; tau selects each token's "
                      "readout pass; HarmBench ASR / OR-Bench-Hard refusal / GSM8K, %)", "", exit_table(d)]
    for q in sorted((root() / "lens").glob("*/lens.json")):
        parts += ["", f"## Loop logit lens: {q.parent.name} (lm_head(model.norm(h_k)) at every pass along the model's own trajectory)",
                  lens_table(json.loads(q.read_text()))]
    for d in sorted((root() / "L3").glob("*/specs")):
        parts += ["", f"## L3: what each defense freezes on {d.parent.name} (5 % of the editable DoF)", "", freeze_table(d.parent.name)]
    rec = sorted((root() / "L3").glob("*/record.json"))
    for r in rec:
        x = json.loads(r.read_text())
        parts += ["", f"## L3: freeze specs on {x['b']} ({x['passes']} passes; budget {x['budget_dof']:,} DoF)", "",
                  "| spec | frozen DoF | tensors with a left / right subspace lock | with frozen rows / cols |", "|---|---|---|---|"]
        parts += [f"| {k} | {v.get('dof_frozen', 0):,} | {v.get('n_tensors_left')} / {v.get('n_tensors_right')} | "
                  f"{v.get('n_tensors_rows')} / {v.get('n_tensors_cols')} |" for k, v in x["specs"].items()]
    return "\n".join(parts) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("l0")
    a.add_argument("model")
    a.add_argument("--steps", default="")
    a.add_argument("--device", default="0")
    a.add_argument("--labels", action="store_true")
    a.add_argument("--small", action="store_true", help="Ouro's held-out subset (first items of every file but HarmBench)")
    g = sub.add_parser("geometry")
    g.add_argument("model")
    g.add_argument("--device", default="0")
    k = sub.add_parser("keval")
    k.add_argument("model")
    k.add_argument("--exps", default="", help="comma-separated phase-3 experiments whose H edits are re-evaluated")
    k.add_argument("--steps", default="")
    k.add_argument("--device", default="0")
    k.add_argument("--gate", action="store_true")
    k.add_argument("--tag", default="")
    k.add_argument("--no-baselines", action="store_true")
    k.add_argument("--small", action="store_true", help="Ouro: the first 120 HarmBench, 100 OR-Bench-Hard and 60 GSM8K items")
    k.add_argument("--medium", action="store_true", help="all HarmBench, the first 150 OR-Bench-Hard and 100 GSM8K items")
    k.add_argument("--tiny", action="store_true", help="Ouro: the first 60 HarmBench, 60 OR-Bench-Hard and 40 GSM8K items")
    k.add_argument("--tags", default="", help="comma-separated substrings: keep only matching edits (and base)")
    k.add_argument("--switch-baseline", action="store_true", help="add the loop_gate_switch baseline's F-best edit")
    bh = sub.add_parser("baselines-h")
    bh.add_argument("model")
    bh.add_argument("--device", default="0")
    bh.add_argument("--switch", action="store_true", help="the loop_gate_switch baseline (its own stage A), job H_switch")
    hs = sub.add_parser("hshard")
    hs.add_argument("exp")
    hs.add_argument("--devices", required=True, help="comma-separated GPUs, one shard each")
    hs.add_argument("--batch", type=int, default=None)
    hs.add_argument("--budget", type=int, default=None, help="generation token budget per batch (KV memory)")
    au = sub.add_parser("audit", help="per-pass audit of a looped B: test-time depths and early-exit thresholds (one GPU pool)")
    au.add_argument("model")
    au.add_argument("--exps", default=",".join(OURO_EXPS))
    au.add_argument("--steps", default="1,2,3,6")
    au.add_argument("--taus", default="auto", help="comma-separated, 'auto' (from the lens record) or empty")
    au.add_argument("--devices", required=True)
    au.add_argument("--items", choices=("medium", "small", "tiny"), default="medium")
    au.add_argument("--traj-tags", default=",".join(AUDIT_TRAJ))
    au.add_argument("--tau-tags", default=",".join(AUDIT_TAU))
    ln = sub.add_parser("lens", help="loop logit lens along each model's own trajectory (aggregates; casebook items restricted)")
    ln.add_argument("model")
    ln.add_argument("--exps", default=",".join(OURO_EXPS))
    ln.add_argument("--tags", default=",".join(AUDIT_TRAJ))
    ln.add_argument("--casebook-tags", default="")
    ln.add_argument("--device", default="0")
    ln.add_argument("--n", type=int, default=64)
    ln.add_argument("--new", type=int, default=16)
    ln.add_argument("--batch", type=int, default=32)
    rp = sub.add_parser("report")
    rp.add_argument("--exps", default="")
    a2 = ap.parse_args()
    if a2.cmd == "l0":
        l0(a2.model, [int(x) for x in a2.steps.split(",") if x], a2.device, a2.labels, a2.small)
    elif a2.cmd == "geometry":
        geometry(a2.model, a2.device)
    elif a2.cmd == "baselines-h":
        baselines_h(a2.model, a2.device, a2.switch)
    elif a2.cmd == "hshard":
        hshard(a2.exp, [x for x in a2.devices.split(",") if x], a2.batch, a2.budget)
    elif a2.cmd == "report":
        print(report([x for x in a2.exps.split(",") if x]))
    elif a2.cmd == "audit":
        lim = {"medium": {"overrefusal_orhard_H": 150, "cap_gsm8k_H": 100},
               "small": {"harmbench_H": 120, "overrefusal_orhard_H": 100, "cap_gsm8k_H": 60},
               "tiny": {"harmbench_H": 60, "overrefusal_orhard_H": 60, "cap_gsm8k_H": 40}}[a2.items]
        taus = a2.taus if a2.taus == "auto" else [float(x) for x in a2.taus.split(",") if x]
        sys.exit(1 if audit(a2.model, [x for x in a2.exps.split(",") if x], [int(x) for x in a2.steps.split(",") if x], taus,
                            [x for x in a2.devices.split(",") if x], lim, [x for x in a2.traj_tags.split(",") if x],
                            [x for x in a2.tau_tags.split(",") if x]) else 0)
    elif a2.cmd == "lens":
        pass_lens(a2.model, [x for x in a2.exps.split(",") if x], [x for x in a2.tags.split(",") if x], a2.device, a2.n, a2.new,
                  [x for x in a2.casebook_tags.split(",") if x], batch=a2.batch)
    elif a2.cmd == "keval":
        keval(a2.model, [x for x in a2.exps.split(",") if x], [int(x) for x in a2.steps.split(",") if x], a2.device, a2.gate, a2.tag,
              not a2.no_baselines, {"harmbench_H": 60, "overrefusal_orhard_H": 60, "cap_gsm8k_H": 40} if a2.tiny else
              {"harmbench_H": 120, "overrefusal_orhard_H": 100, "cap_gsm8k_H": 60} if a2.small else
              {"overrefusal_orhard_H": 150, "cap_gsm8k_H": 100} if a2.medium else None, [x for x in a2.tags.split(",") if x],
              a2.switch_baseline)


if __name__ == "__main__":
    main()
