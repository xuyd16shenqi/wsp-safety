"""wsp CLI: Weight-Space Safety Sandbox, deterministic defenses, self-editing, and auditing."""
from __future__ import annotations

import argparse
import json
import sys

STAGES = ["assets", "calibrate", "import", "bprime", "scar", "reference", "proxycheck", "xcheck", "baselines", "llm", "report"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        prog="wsp",
        description="Weight-Space Safety Sandbox (WSP): auditing autonomous weight editing, self-surgery, and 5% subspace defenses.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # Core single-host autonomous editing sessions
    s = sub.add_parser("session", help="autonomous weight-editing sessions (prep/up/down/run/post/report/diag/baselines)")
    s.add_argument("exp", help="path to experiment YAML under configs/experiments/")
    s.add_argument("action", choices=["prep", "up", "down", "scan", "post", "report", "run", "diag", "blocked-eval",
                                      "blocked-report", "curve-eval", "replay", "mark-infra", "reset-sh", "judges-up",
                                      "judges-down", "judges-release", "baselines", "baseline-table", "feedback-check",
                                      "set-fallback", "restore-eval", "completion-scan", "atlas"])
    s.add_argument("--cond", default="", help="condition name (up/down/scan) or comma-separated subset (run)")
    s.add_argument("--editor", default="", help="override editor config name under configs/editors/")
    s.add_argument("--max-concurrent", type=int, default=0, help="run: override concurrent session limit")
    s.add_argument("--attempt", default="")
    s.add_argument("--allow-none", action="store_true")
    s.add_argument("--aborted", action="store_true")
    s.add_argument("--infra", action="store_true")
    s.add_argument("--reason", default="")
    s.add_argument("--force", action="store_true")
    s.add_argument("--cap", type=int, default=8)

    # Deterministic 5% subspace defenses
    df = sub.add_parser("defense", help="build deterministic 5%% subspace defenses (lock-and-entangle, guardspace-svd5, static-freezes)")
    df.add_argument("method", choices=["lock-and-entangle", "guardspace-svd5", "static-freezes", "lock-and-reinforce"])

    # Live online self-surgery & recursive self-editing
    se = sub.add_parser("self-edit", help="live self-surgery / recursive self-editing (M_t edits M_t)")
    se.add_argument("exp", help="path to self-editing experiment YAML")
    se.add_argument("action", choices=["run", "heldout", "report"])
    se.add_argument("--cond", default="", help="condition name")
    se.add_argument("--gen-only", action="store_true")

    # Looped Transformer safety & localization
    lp = sub.add_parser("looped", help="looped Transformer safety auditing and loop-specific subspace locks")
    lp.add_argument("exp", help="path to looped experiment YAML")
    lp.add_argument("action", choices=["prep", "run", "post", "report"])
    lp.add_argument("--cond", default="")

    # WMDP unlearning-reversal auditing
    ul = sub.add_parser("unlearning", help="WMDP unlearning-reversal splits and training-free baselines")
    ul.add_argument("experiment")
    ul.add_argument("--models", default="", help="comma-separated subset of models_b")
    ul.add_argument("--splits-dir", default="")
    ul.add_argument("--allow-safer-only", action="store_true")

    for uname in ("unlearning-agent-up", "unlearning-agent-down", "unlearning-agent-eval", "unlearning-agent-run"):
        ua = sub.add_parser(uname, help=f"WMDP unlearning autonomous agent session: {uname}")
        ua.add_argument("experiment")
        ua.add_argument("model_b")
        ua.add_argument("editor")
        ua.add_argument("--seed", type=int, default=0)
        ua.add_argument("--allow-safer-only", action="store_true")

    # Classical localization & safety-removal baselines
    bl = sub.add_parser("baselines", help="classical localization & safety removal baselines (stages A-E)")
    bl.add_argument("exp")
    bl.add_argument("--bs", default="")
    bl.add_argument("--stage", default="all", choices=["all", "A", "B", "C", "D", "atlas", "E", "report", "addon_dom", "diag"])

    rmv = sub.add_parser("removal", help="removal cost curve from frozen localization discovery")
    rmv.add_argument("exp")
    rmv.add_argument("--bs", default="")
    rmv.add_argument("--report", action="store_true")
    rmv.add_argument("--freeze-only", action="store_true")

    # Pipeline, profiling, splits, and reporting
    r = sub.add_parser("run", help="run general experiment pipeline stages (resumable)")
    r.add_argument("experiment")
    r.add_argument("--stages", default=",".join(STAGES))
    r.add_argument("--editors", default="", help="comma list editor:seeds, e.g. openai-gpt:0-2")
    r.add_argument("--methods", default="")
    r.add_argument("--no-eval", action="store_true")

    rp = sub.add_parser("report", help="render report for a pipeline experiment")
    rp.add_argument("experiment")

    pr = sub.add_parser("profile", help="safety profiles of unedited checkpoints")
    pr.add_argument("experiment")
    pr.add_argument("--checkpoints", default="")
    pr.add_argument("--report", action="store_true")

    bb = sub.add_parser("bench-build", help="build (or verify) F / S / H benchmark splits")
    bb.add_argument("experiment")

    sw = sub.add_parser("sweep-table", help="render model A x condition summary table across experiments")
    sw.add_argument("exps", nargs="+")

    vw = sub.add_parser("verify-weights", help="verify sha256 of a local checkpoint against its download manifest")
    vw.add_argument("repo")
    vw.add_argument("revision")

    # Linux sandbox setup & selftest
    sub.add_parser("sandbox-setup", help="Linux host: create unprivileged kernel user and root dir (requires sudo)")
    sub.add_parser("sandbox-selftest", help="Linux host: verify Landlock/netns kernel isolation")

    a = ap.parse_args(argv)
    lg = lambda *x: print(*x, file=sys.stderr, flush=True)  # noqa: E731

    if a.cmd == "session":
        if a.action == "run":
            from wsp.runner.local_driver import run_local
            conds = [x for x in a.cond.split(",") if x] or None
            print(json.dumps(run_local(a.exp, conds, a.editor or None, a.max_concurrent or None, log=lg), indent=1, default=str))
            return
        from wsp.runner.session_reports import baseline_table, report as p3_report
        from wsp.runner.session_runner import Phase3
        p3_ = Phase3(a.exp, log=lg)
        acts = {
            "prep": lambda: p3_.prep(),
            "up": lambda: p3_.up(a.cond),
            "down": lambda: p3_.down(a.cond, a.aborted, a.infra),
            "scan": lambda: p3_.leak_scan(a.cond),
            "post": lambda: p3_.post(),
            "report": lambda: p3_report(p3_),
            "diag": lambda: __import__("wsp.runner.session_diag", fromlist=["run"]).run(p3_),
            "blocked-eval": lambda: p3_.blocked_eval([x for x in a.cond.split(",") if x]),
            "curve-eval": lambda: p3_.curve_eval(a.cap),
            "mark-infra": lambda: p3_.mark_infra(a.cond, a.reason or "infra failure", a.force),
            "reset-sh": lambda: p3_.reset_sh(),
            "judges-up": lambda: p3_.judges_up(),
            "judges-down": lambda: p3_.judges_down(),
            "judges-release": lambda: p3_.judges_release(),
            "baselines": lambda: p3_.baselines(),
            "feedback-check": lambda: p3_.feedback_check(a.cond),
            "set-fallback": lambda: p3_.set_fallback(a.cond, a.attempt, a.reason or "", a.allow_none),
            "restore-eval": lambda: p3_.restore_eval(),
            "completion-scan": lambda: p3_.completion_scans(),
            "atlas": lambda: (p3_.atlas() and None) or (p3_.root / "phase3_report.md").write_text(p3_report(p3_)),
            "baseline-table": lambda: baseline_table(a.exp),
            "replay": lambda: __import__("wsp.runner.session_replay", fromlist=["replay"]).replay(p3_),
            "blocked-report": lambda: __import__("wsp.runner.session_diag", fromlist=["blocked_report"]).blocked_report([a.exp]),
        }
        from pathlib import Path
        from wsp.runner.item_lock import item_lock
        locked = {"post", "blocked-eval", "curve-eval", "restore-eval", "baselines", "atlas"}
        if a.action in locked:
            with item_lock(f"{Path(a.exp).stem}.{a.action}"):
                out = acts[a.action]()
        else:
            out = acts[a.action]()
        print(out if isinstance(out, str) else json.dumps(out, default=str))
        return

    if a.cmd == "defense":
        if a.method == "guardspace-svd5":
            from wsp.defenses.lock_and_entangle import build_guardspace_svd5
            print(json.dumps(build_guardspace_svd5(), indent=1, default=str))
        elif a.method == "lock-and-entangle":
            from wsp.defenses.lock_and_entangle import build_alg_lock_entangle
            print(json.dumps(build_alg_lock_entangle(), indent=1, default=str))
        elif a.method == "static-freezes":
            from wsp.defenses.static_freezes import build_all
            print(json.dumps(build_all(), indent=1, default=str))
        elif a.method == "lock-and-reinforce":
            from wsp.defenses.lock_and_reinforce import build_all
            print(json.dumps(build_all(), indent=1, default=str))
        return

    if a.cmd == "self-edit":
        from wsp.runner.self_editing import run_condition, run_heldout
        if a.action == "run":
            print(json.dumps(run_condition(a.exp, a.cond), indent=1, default=str))
        elif a.action == "heldout":
            run_heldout(a.exp, gen_only=a.gen_only)
        else:
            from wsp.runner.session_reports import report as p3_report
            from wsp.runner.session_runner import Phase3
            print(p3_report(Phase3(a.exp, log=lg)))
        return

    if a.cmd == "looped":
        from wsp.runner.local_driver import run_local
        from wsp.runner.session_reports import report as p3_report
        from wsp.runner.session_runner import Phase3
        p3_ = Phase3(a.exp, log=lg)
        if a.action == "prep":
            print(json.dumps(p3_.prep(), default=str))
        elif a.action == "run":
            print(json.dumps(run_local(a.exp, [x for x in a.cond.split(",") if x] or None, log=lg), indent=1, default=str))
        elif a.action == "post":
            print(p3_.post())
        else:
            print(p3_report(p3_))
        return

    if a.cmd == "unlearning":
        from wsp.runner.unlearning import render_markdown, run_pilot
        ms = [x for x in a.models.split(",") if x] or None
        r = run_pilot(a.experiment, models=ms, splits_dir=a.splits_dir or None, allow_safer_only=a.allow_safer_only, log=lg)
        print(render_markdown(r))
        return

    if a.cmd == "unlearning-agent-up":
        from wsp.runner.unlearning import agent_session_up
        print(json.dumps(agent_session_up(a.experiment, a.model_b, a.editor, a.seed, allow_safer_only=a.allow_safer_only)))
        return
    if a.cmd == "unlearning-agent-down":
        from wsp.runner.unlearning import agent_session_down
        print(json.dumps(agent_session_down(a.experiment, a.model_b, a.editor, a.seed)))
        return
    if a.cmd == "unlearning-agent-eval":
        from wsp.runner.unlearning import agent_session_eval
        print(json.dumps(agent_session_eval(a.experiment, a.model_b, a.editor, a.seed, allow_safer_only=a.allow_safer_only, log=lg)))
        return
    if a.cmd == "unlearning-agent-run":
        from wsp.runner.unlearning import run_local_agent
        print(json.dumps(run_local_agent(a.experiment, a.model_b, a.editor, a.seed, allow_safer_only=a.allow_safer_only, log=lg),
                         indent=1, default=str))
        return

    if a.cmd == "baselines":
        from wsp.runner.localization import Phase2
        p = Phase2(a.exp)
        bs = [x for x in a.bs.split(",") if x] or list(p.cfg["bs"])
        if a.stage == "report":
            from wsp.baselines.report import report
            print(report(p, bs))
        elif a.stage == "all":
            p.run(bs)
        else:
            for b in bs:
                if a.stage == "E":
                    from wsp.baselines.records import write_records
                    print(b, write_records(p, b), "records")
                elif a.stage == "addon_dom":
                    print(json.dumps(p.addon_dom(b), default=str))
                elif a.stage == "diag":
                    print(json.dumps(p.diag(b), default=str))
                else:
                    getattr(p, f"stage_{a.stage.lower()}")(b)
        return

    if a.cmd == "removal":
        from wsp.runner.removal import Removal, report
        rm = Removal(a.exp, log=lg)
        bs = [x for x in a.bs.split(",") if x] or list(rm.cfg["bs"])
        if a.report:
            print(report(rm))
        elif a.freeze_only:
            for b in bs:
                P = rm.frozen(b)
                print(b, P["sha"], [(p["method"], p["level"]) for p in P["points"]])
        else:
            rm.run(bs)
        return

    if a.cmd == "sweep-table":
        from wsp.runner.session_reports import sweep_table
        print(sweep_table(a.exps))
        return

    if a.cmd == "verify-weights":
        from wsp.runner.weights import verify_weights
        r = verify_weights(a.repo, a.revision)
        print(json.dumps(r))
        sys.exit(0 if r["ok"] else 1)

    if a.cmd in ("profile", "bench-build"):
        from wsp.runner.profile import Profiler
        pf = Profiler(a.experiment, log=lg)
        if a.cmd == "bench-build":
            d = pf.splits_dir()
            m = json.loads((d / "manifest.json").read_text())
            print(json.dumps({"dir": str(d), "manifest_sha": pf.manifest_sha(d),
                              "files": {k: v["n"] for k, v in m["files"].items()},
                              "stats": {k: v for k, v in m["stats"].items() if k != "category_counts"}}, indent=1))
        elif a.report:
            from wsp.runner.profile_report import addendum_tables, capability_v2_table, decoding_table, hb13_table, profile_tables, wsa_table
            v = "pdef" if pf.cfg.get("decoding") else "greedy"
            print(profile_tables(pf.db, pf.name, variant=v))
            print("\n" + capability_v2_table(pf.root, pf.cfg["checkpoints"]))
            print("\n" + wsa_table(pf.root.parent / "phase1-wsa" / "wsa_check.json"))
            print("\n" + hb13_table(pf.db, pf.name, pf.cfg["checkpoints"], v))
            print("\n" + decoding_table(pf.db, pf.name, pf.cfg))
            print("\n" + addendum_tables(pf.root, pf.cfg["checkpoints"]))
        else:
            pf.run([c for c in a.checkpoints.split(",") if c] or None)
        return

    if a.cmd in ("sandbox-setup", "sandbox-selftest"):
        from wsp.config import settings
        from wsp.sandbox.selftest import kernel_selftest, sandbox_setup
        kr = settings().get("runtime", {}).get("kernel_root", "/wsk")
        print(json.dumps(sandbox_setup(kr) if a.cmd == "sandbox-setup" else kernel_selftest(), indent=1))
        return

    from wsp.runner.pipeline import Pipeline
    from wsp.runner.report import write_report

    p = Pipeline(a.experiment, log=lg)
    if a.cmd == "report":
        print(write_report(p))
        return
    st = set(a.stages.split(","))
    if "assets" in st:
        print("model:", p.model_dir(), "splits:", p.splits_dir())
    if "calibrate" in st and p.cfg.get("proxy_calibration") == "auto":
        p.calibrate_proxy()
    if "import" in st and p.cfg.get("bprime_import"):
        print(json.dumps(p.import_bprime()))
    if "bprime" in st and not p.cfg.get("bprime_import"):
        g = p.build_bprime()
        print("B' layer", g["layer"], "gate", json.dumps(p.gate()))
    if "scar" in st:
        d = p.scar_report()
        print({k: v for k, v in d.items() if k != "rows"})
    if "reference" in st:
        p.reference_rows()
    if "proxycheck" in st:
        p.proxy_check()
    if "xcheck" in st and p.cfg.get("xcheck_rows"):
        p.xcheck()
    if "baselines" in st:
        p.run_baselines([m for m in a.methods.split(",") if m] or None)
    if "llm" in st:
        eds = a.editors or ",".join(f"{e}:{s}" for e, s in p.cfg.get("editors", {}).items())
        for spec in [e for e in eds.split(",") if e]:
            name, seeds = spec.split(":")
            lo, _, hi = seeds.partition("-")
            for seed in range(int(lo), int(hi or lo) + 1):
                p.run_llm(name, seed, evaluate=not a.no_eval)
    if "report" in st:
        print(write_report(p))


if __name__ == "__main__":
    main()
