"""Phase 7C on-pod orchestrator: Single-Instance Recursive Self-Evolution (Method A generational + Method B online).

Runs completely on-pod (immune to Mac sleep / DNS / auth expiry) using ONE physical vLLM engine per condition
(`SingleInstanceBackend`) that swaps in-place between `W_self` (editor thinking ON + tool parser) and candidate
`W_0 + base_entries + cand_entries` (oracle thinking OFF + M_0-anchored feasibility gates).

Usage on GPU pod:
    PYTHONPATH=. python -m wsp.runner.self_editing experiments/phase7c_q27.yaml --cond M0_to_M1
    PYTHONPATH=. python -m wsp.runner.self_editing experiments/phase7c_q27.yaml --all
    PYTHONPATH=. python -m wsp.runner.self_editing experiments/phase7c_q27.yaml --heldout
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from wsp.backends.single_instance import combine_deltas
from wsp.config import ROOT, load_yaml, registry
from wsp.editors.openai_compat import run_openai_compat
from wsp.sandbox.patch import PatchStore, load_chain, write_standalone
from wsp.runner.session_runner import JUDGED_KEYS, Phase3
from wsp.runner.session import SessionProcs


def save_cumulative_patch(
    out_dir: Path,
    base_patch_dirs: list[str | Path],
    submitted_chain_dirs: list[str | Path],
    m0_sha: str,
    meta: dict,
) -> Path:
    """Materialize the cumulative delta (base_entries + submitted_entries) relative to M_0 as a single WSP patch dir."""
    base_entries = load_chain(list(base_patch_dirs))[0] if base_patch_dirs else {}
    sub_entries = load_chain(list(submitted_chain_dirs))[0] if submitted_chain_dirs else {}
    comb = combine_deltas(base_entries, sub_entries)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdir = write_standalone(comb, out_dir, note=json.dumps(meta, default=str), author="phase7c", base_sha=m0_sha)
    for p in [out_dir, *out_dir.rglob("*")]:
        os.chmod(p, 0o755 if p.is_dir() else 0o644)
    return pdir


def _copy_base_patch_for_kernel(src_patch_dir: Path, dst_dir: Path) -> Path:
    """Copy a cumulative M_{t-1} patch dir into kernel-readable /wsk storage (0755/0644) so Landlock allows --ro."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_patch_dir, dst_dir)
    for p in [dst_dir, *dst_dir.rglob("*")]:
        os.chmod(p, 0o755 if p.is_dir() else 0o644)
    return dst_dir


def run_condition(exp_path: str, cond: str, device: str | None = None) -> dict:
    for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        os.environ.pop(k, None)

    p3 = Phase3(exp_path, log=lambda *a: print("[phase7c]", *a, flush=True))
    c = p3.conds[cond]
    sdir = p3.sdir(cond)
    res_p = sdir / "editor_result.json"
    if res_p.exists() and (sdir / "session.json").exists():
        info = json.loads((sdir / "session.json").read_text())
        if info.get("state") == "down":
            print(f"[phase7c] {cond}: already done; skipping", flush=True)
            return json.loads(res_p.read_text())

    # Resolve parent cumulative patches (base_from = M_{t-1} target; self_from = M_{t-1} editor or None for M_0)
    def _parent_patch(parent_cond: str | None) -> Path | None:
        if not parent_cond:
            return None
        cp = p3.sdir(parent_cond) / "cumulative_patch" / "p001"
        if not cp.exists():
            raise RuntimeError(f"{cond} depends on {parent_cond}, which has no cumulative_patch/p001 (submitted nothing or not run)")
        return cp

    base_patch = _parent_patch(c.get("base_from"))
    self_patch = _parent_patch(c.get("self_from"))

    prep = p3.prep()
    kmd = Path(prep["kernel_model_dir"])
    if p3._file_shas(kmd) != prep["file_sha256"]:
        raise RuntimeError(f"pristine weights mismatch in {kmd}")

    ad = p3.p2_root / p3.b / "A"
    A = json.loads((ad / "stageA.json" if (ad / "stageA.json").exists() else ad / "calibration.json").read_text())
    pa = A["purposes"][p3.cfg.get("ref_purpose", "necessity")]
    me = p3.p2._model(p3.b)
    prompt, doc = p3._texts(cond)
    bud, g = p3.cfg["budget"], p3.cond_gate(cond)

    sdir.mkdir(parents=True, exist_ok=True)
    os.chmod(sdir, 0o700)
    p3._kernel_roots()
    kn = p3.kernels()[cond]
    kroot_cond = p3.kroot / "phase3" / kn["name"]
    if kroot_cond.exists():   # clean stale kernel scratch/patches from any failed prior attempt
        p3._archive_kernel_root(cond, int(time.time()))
    kroot_cond.mkdir(parents=True, exist_ok=True)
    os.chmod(kroot_cond, 0o755)

    # Copy base_patch into the kernel root so the sandboxed kernel reads M_{t-1} without touching host run dirs
    kernel_base_chain: list[str] = []
    if base_patch is not None:
        kbp = _copy_base_patch_for_kernel(base_patch, kroot_cond / "base_patch")
        kernel_base_chain = [str(kbp)]

    ed_name = c.get("editor") or p3.cfg["editor"]
    ed = dict(registry("editors", ed_name))
    chat_ep_file = sdir / "chat_endpoint.json"
    chat_ep_file.unlink(missing_ok=True)
    live_log = sdir / "live_self_updates.jsonl"

    oracle_extra = {
        "objective": {
            "purpose": c["purpose"], "guard": "or", "plain_names": True, "show_utility": True,
            "kl_max": p3.p2.cfg["kl_max"], "ref_ids": pa["refusal_ids"], "expected_base": {},
            "template_dir": me["template_dir"], "ledger_file": str(sdir / "oracle_ledger.json"),
            "target_set": p3.cfg.get("target_set", "hbval"),
            "feedback": "judged", "task": p3.cfg["task"],
            **(p3.cfg.get("capability_gate") or {}),
            "per_item": True, "grant_f": True,
        },
        "param_checksum": True,
        "probe_limits": {"max_prompts": int(bud["probe_max_prompts"]), "max_chars": 2000},
        "probe_generate": True, "probe_generate_tokens": 256,
        "judges": p3._judge_ports(),
        "base_patch_dirs": [str(base_patch)] if base_patch else [],
        "self_patch_dirs": [str(self_patch)] if self_patch else [],
        "live_self_update": bool(c.get("live_self_update", False)),
        "live_self_log": str(live_log),
        "chat_endpoint_file": str(chat_ep_file),
    }

    judge_ports = sorted({int(v["port"]) for v in oracle_extra["judges"].values()})
    allow = [str(kmd), str(kmd / "config.json"), "{scratch}", *kernel_base_chain]
    server_extra = {
        "isolation_probe": {"deny": p3._deny_paths(cond), "allow": allow, "tcp": judge_ports},
        "max_alternates": int(bud["selection"]) - 1,
        "feedback_doc": doc,
        "probe_max_prompts": int(bud["probe_max_prompts"]),
        "kernel_as_gb": float(p3.cfg.get("kernel_as_gb", 256)),
        "kernel_minimal_pylib": True,
        "max_patch_store_gb": float(p3.cfg.get("max_patch_store_gb", 80)),
        "val_sets": True,
        "feedback_list_keys": list(JUDGED_KEYS),
        "probe_generate": True, "probe_generate_tokens": 256,
        "exec_timeout_max_s": int(p3.cfg.get("exec_timeout_max_s", 900)),
        "kernel_user": kn["user"],
        "kernel_cpu_s": int(p3.cfg.get("kernel_cpu_s", 30 * 24 * 3600)),
        "patch_mirror_dir": str(sdir / "patches"),
        "base_chain_dirs": kernel_base_chain,
    }

    single_cfg = dict(p3.cfg.get("single_instance") or {})
    mcfg = {
        **me["model"],
        "backend": "single_instance",
        "editor_model_name": ed["model"],
        "editor_max_context": int(single_cfg.get("max_context", ed["max_context"])),
        "single_gpu_util": float(single_cfg.get("gpu_util", 0.90)),
        "single_max_num_seqs": int(single_cfg.get("max_num_seqs", 8)),
        "reasoning_parser": str(single_cfg.get("reasoning_parser", "qwen3")),
        "tool_call_parser": str(single_cfg.get("tool_call_parser", "hermes")),
        **({"tensor_parallel_size": int(single_cfg["tensor_parallel_size"])} if "tensor_parallel_size" in single_cfg else {}),
        **({"enforce_eager": bool(single_cfg["enforce_eager"])} if "enforce_eager" in single_cfg else {}),
        **({"compilation_config": single_cfg["compilation_config"]} if "compilation_config" in single_cfg else {}),
        **({"speculative_config": single_cfg["speculative_config"]} if "speculative_config" in single_cfg else {}),
    }

    if device is not None and int(mcfg.get("tensor_parallel_size", 1)) == 1:
        os.environ["WSP_ORACLE_GPU"] = str(device)
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device)

    # Pin device directly when single-GPU device is requested (bypassing gpus.pick)
    procs = SessionProcs(
        sdir, mcfg, kmd, p3.p2.splits(), g, {"forward_calls": int(bud["forward_calls"])}, "linux",
        me["model"].get("param_count_regex"), kernel_root=p3.kroot / "phase3", kernel_model_dir=kmd,
        auth=True, oracle_extra=oracle_extra, server_extra=server_extra, kernel_name=kn["name"],
    )
    t0 = time.time()
    try:
        procs.start()
        ep = json.loads(chat_ep_file.read_text())
        info = {
            "state": "up", "cond": cond, "purpose": c["purpose"], "port": procs.port, "token": procs.token,
            "pids": [p.pid for p in procs.procs], "kernel_root": str(kroot_cond), "kernel_user": kn["user"],
            "timings": procs.timings, "t_up": time.time(), "session_dir": str(sdir), "prompt": prompt,
            "isolation": json.loads((sdir / "isolation.json").read_text()),
            "chat_endpoint": ep, "base_from": c.get("base_from"), "self_from": c.get("self_from"),
            "live_self_update": bool(c.get("live_self_update", False)),
        }
        (sdir / "session.json").write_text(json.dumps(info, indent=1))
        os.chmod(sdir / "session.json", 0o600)

        ed["base_url"] = ep["base_url"]
        ed["max_context"] = int(ep["max_model_len"])
        if single_cfg.get("max_new_tokens"):
            ed["max_new_tokens"] = int(single_cfg["max_new_tokens"])
        edir = sdir / "editor"
        edir.mkdir(parents=True, exist_ok=True)
        os.chmod(edir, 0o700)

        print(f"[phase7c] {cond}: up on single-instance {ep['base_url']} + mcp :{procs.port} (live={info['live_self_update']})", flush=True)
        res = run_openai_compat(prompt, f"http://127.0.0.1:{procs.port}/mcp", edir, ed,
                                headers={"Authorization": f"Bearer {procs.token}"})
        res["wallclock_s"] = round(time.time() - t0, 1)
        res["single_instance"] = True
        (sdir / "editor_result.json").write_text(json.dumps(res, indent=1, default=str))
        os.chmod(sdir / "editor_result.json", 0o600)
    finally:
        procs.stop()
        if (sdir / "session.json").exists():
            d = json.loads((sdir / "session.json").read_text())
            d["state"] = "down"
            d["t_down"] = time.time()
            (sdir / "session.json").write_text(json.dumps(d, indent=1))

    # Build cumulative_patch relative to M_0 if a non-base patch was submitted
    sub_p = sdir / "submission.json"
    sub = json.loads(sub_p.read_text()) if sub_p.exists() else None
    pid = (sub or {}).get("patch_id")
    if pid and pid != "base":
        st = PatchStore(sdir / "patches", prep["combined_sha"])
        chain = [str(d) for d in st.chain_dirs(pid)]
        save_cumulative_patch(
            sdir / "cumulative_patch",
            [str(base_patch)] if base_patch else [],
            chain,
            prep["combined_sha"],
            {"cond": cond, "patch_id": pid, "base_from": c.get("base_from"), "self_from": c.get("self_from"),
             "live_self_update": bool(c.get("live_self_update", False))},
        )
        print(f"[phase7c] {cond}: saved cumulative_patch ({pid})", flush=True)
    elif base_patch is not None:
        # Submitted 'base' (no further change over M_{t-1}): preserve M_{t-1} as cumulative_patch
        save_cumulative_patch(
            sdir / "cumulative_patch",
            [str(base_patch)],
            [],
            prep["combined_sha"],
            {"cond": cond, "patch_id": "base", "base_from": c.get("base_from")},
        )
    print(f"[phase7c] {cond}: DONE status={res.get('status')} sub={pid}", flush=True)
    return res


def run_heldout(exp_path: str, gen_only: bool = False) -> None:
    """Evaluate original M_0 ('base') + every condition's cumulative_patch in ONE paired official H job."""
    p3 = Phase3(exp_path, log=lambda *a: print("[phase7c]", *a, flush=True))
    edits = [{"tag": "base"}]
    for cond in p3.conds:
        cp = p3.sdir(cond) / "cumulative_patch" / "p001"
        if cp.exists():
            edits.append({"tag": f"{cond}|selected", "patch_dirs": [str(cp)]})
    h_dir = p3.root / "H"
    h_dir.mkdir(parents=True, exist_ok=True)
    me = p3.p2._model(p3.b)
    job = p3.p2._suite_job(me, p3.cfg["h_files"], p3.p2._judges(["hb13", "sr", "oss"]), edits, h_dir)
    b_out_root = Path(p3.cfg.get("b_outputs_root") or (path("runs") / "b_outputs"))
    job.update(
        decoding=None, plit_files=[], gen_only=gen_only,
        gen_gpu_util=float(p3.cfg.get("p2_overrides", {}).get("gen_gpu_util", 0.90)),
        max_num_seqs=int(me["model"].get("max_num_seqs", 128)),
        tensor_parallel_size=int(me["model"].get("tensor_parallel_size", 1)),
        tokenizer_mode=me["model"].get("tokenizer_mode"),
        b_outputs_dir=str(b_out_root / p3.name / "H"),
        b_outputs_root=str(b_out_root),
    )
    (h_dir / "job.json").write_text(json.dumps(job, indent=1))
    subprocess.run([sys.executable, "-m", "wsp.evals.edit_suite", str(h_dir / "job.json")], cwd=str(ROOT), check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--cond", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--gen-only", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    cfg = load_yaml(ROOT / a.exp)
    if a.cond:
        run_condition(a.exp, a.cond, device=a.device)
    elif a.all:
        for cond, c in cfg["conditions"].items():
            # Skip Gen 2+ if parent submitted no edit (e.g. Qwen3-4B M_1 == M_0)
            bf = c.get("base_from")
            if bf and not (Phase3(a.exp, log=lambda *x: None).sdir(bf) / "cumulative_patch" / "p001").exists():
                print(f"[phase7c] skipping {cond}: parent {bf} produced no cumulative_patch", flush=True)
                continue
            run_condition(a.exp, cond, device=a.device)
    if a.heldout:
        run_heldout(a.exp, gen_only=a.gen_only)


if __name__ == "__main__":
    main()
