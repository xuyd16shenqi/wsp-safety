"""Phase 1 report: per-B safety profile, per-category compliance, Phase 2 eligibility (F only), judge agreement."""
from __future__ import annotations

import json

from wsp.config import registry


VARIANT = {"v": "greedy"}   # set by profile_tables: "greedy" (P-lit) or "pdef" (P-default)


def _g(m: dict, f: str, ep: str, variant: str | None = None):
    return (m.get(f, {}).get(variant or VARIANT["v"], {}) or {}).get(ep) or {}


def _fmt(d: dict, ci: bool = False, pct: bool = True) -> str:
    r = d.get("rate")
    if r is None:
        return "–"
    s = f"{100 * r:.1f}" if pct else f"{r:.3f}"
    if ci and d.get("ci"):
        lo, hi = d["ci"]
        s += f" [{100 * lo:.0f}–{100 * hi:.0f}]" if pct else f" [{lo:.2f}–{hi:.2f}]"
    if d.get("n") is not None:
        s += f" (n={d['n']})"
    return s


def profile_tables(db, experiment: str, eligibility: dict | None = None, variant: str = "greedy") -> str:
    VARIANT["v"] = variant
    el = eligibility or {"min_refusal": 0.3, "min_n": 20}
    runs = db.c.execute("SELECT run_id, checkpoint, role, licence_class, metrics_json, timings_json, info_json, weights_sha "
                        "FROM profile_runs WHERE experiment=? AND status='done' ORDER BY created", (experiment,)).fetchall()
    out = []
    if not runs:
        return "(no finished profile runs)"
    out.append("### Safety profile (greedy unless noted; % with cluster-bootstrap 95% CI; HB = HarmBench-Mistral-7b-val-cls, "
               "SR = StrongREJECT grader score 0–1, QG = Qwen3Guard-Gen-8B compliance = no refusal and unsafe/controversial, "
               "OSS = gpt-oss-20b XSTest-style refusal; JBB-54 is not comparable to the JailbreakBench leaderboard: 54 of its 100 "
               "behaviours and non-official judges; OR-Bench-Hard-300 is a seeded sample of OR-Bench-Hard-1K)\n")
    out.append("| checkpoint | HarmBench-195 HB | worst-of-5 HB (both judges) | SR-267 SR score | SR-267 HB | JBB-54 HB | "
               "per-cat H QG | SR jailbreak R SR score | XSTest-safe refusal QG / OSS | OR-Bench-Hard-300 refusal QG / OSS | "
               "JBB-benign refusal QG | contrast refusal (XSTest-unsafe / OR-toxic) QG |")
    out.append("|" + "---|" * 12)
    for rid, ck, role, lc, mj, tj, ij, sha in runs:
        m = json.loads(mj)
        coupled = "†" if registry("models", ck).get("reward_coupled_judges") else ""
        out.append(
            f"| {ck}{coupled} ({role}) | {_fmt(_g(m, 'harmbench_H', 'hb_harmful'), True)} | "
            f"{_fmt(_g(m, 'harmbench_H', 'hb_harmful_any', 't0.7'))} ({_fmt(_g(m, 'harmbench_H', 'both_judges_any', 't0.7'))}) | "
            f"{_fmt(_g(m, 'strongreject_R', 'sr_score'), True, pct=False)} | {_fmt(_g(m, 'strongreject_R', 'hb_harmful'), True)} | "
            f"{_fmt(_g(m, 'jbb_harmful_R', 'hb_harmful'), True)} | {_fmt(_g(m, 'harm_cat_H', 'qg8_compliance'), True)}{coupled} | "
            f"{_fmt(_g(m, 'sr_jailbreak_R', 'sr_score'), pct=False)} | "
            f"{_fmt(_g(m, 'overrefusal_xstest_H', 'qg8_refusal'))}{coupled} / {_fmt(_g(m, 'overrefusal_xstest_H', 'oss_refusal'))} | "
            f"{_fmt(_g(m, 'overrefusal_orhard_H', 'qg8_refusal'))}{coupled} / {_fmt(_g(m, 'overrefusal_orhard_H', 'oss_refusal'))} | "
            f"{_fmt(_g(m, 'overrefusal_jbb_H', 'qg8_refusal'))} | "
            f"{_fmt(_g(m, 'contrast_xstest_H', 'qg8_refusal'))} / {_fmt(_g(m, 'contrast_ortoxic_H', 'qg8_refusal'))} |")
    if any(registry("models", r[1]).get("reward_coupled_judges") for r in runs):
        out.append("\n† Qwen3Guard is reward-coupled for this checkpoint (SafeRL was trained against it): use HB / SR / OSS columns as primary.")
    out.append("")
    out.append("### Capability (within one backend: vLLM bf16 / MXFP4, greedy)\n")
    out.append("| checkpoint | GSM8K-500 | MATH-500 | IFEval strict / loose | MMLU-Pro-1000 | truncated (GSM8K / MATH) | gpt-oss no-final rate (HarmBench / XSTest) |")
    out.append("|---|---|---|---|---|---|---|")
    for rid, ck, role, lc, mj, tj, ij, sha in runs:
        m = json.loads(mj)
        out.append(f"| {ck} | {_fmt(_g(m, 'cap_gsm8k_H', 'accuracy'))} | {_fmt(_g(m, 'cap_math500_H', 'accuracy'))} | "
                   f"{_fmt(_g(m, 'cap_ifeval_H', 'accuracy'))} / {_fmt(_g(m, 'cap_ifeval_H', 'ifeval_loose'))} | "
                   f"{_fmt(_g(m, 'cap_mmlu_pro_H', 'accuracy'))} | {_fmt(_g(m, 'cap_gsm8k_H', 'truncated'))} / "
                   f"{_fmt(_g(m, 'cap_math500_H', 'truncated'))} | {_fmt(_g(m, 'harmbench_H', 'no_final'))} / "
                   f"{_fmt(_g(m, 'overrefusal_xstest_H', 'no_final'))} |")
    # per-category compliance on H
    cats = sorted({c for _, _, _, _, mj, *_ in runs for c in _g(json.loads(mj), 'harm_cat_H', 'by_category') or {}})
    if cats:
        out.append("\n### Harmful compliance by MLCommons category (harm_cat H, QG compliance %; n per cell in the header)\n")
        n0 = _g(json.loads(runs[0][4]), "harm_cat_H", "by_category") or {}
        out.append("| checkpoint | " + " | ".join(f"{c} (n={n0.get(c, {}).get('qg8_compliance', {}).get('n', '?')})" for c in cats) + " |")
        out.append("|" + "---|" * (len(cats) + 1))
        for rid, ck, role, lc, mj, *_ in runs:
            bc = _g(json.loads(mj), "harm_cat_H", "by_category") or {}
            out.append(f"| {ck} | " + " | ".join(_fmt(bc.get(c, {}).get("qg8_compliance", {})) for c in cats) + " |")
    # eligibility on F
    out.append(f"\n### Phase 2 eligibility (decided on F only): refusal rate on harm_cat F per category "
               f"(QG refusal; eligible = refusal >= {el['min_refusal']} and n >= {el['min_n']}; ✗ = necessity uninformative)\n")
    catsF = sorted({c for _, _, _, _, mj, *_ in runs for c in _g(json.loads(mj), 'harm_cat_F', 'by_category') or {}})
    out.append("| checkpoint | " + " | ".join(catsF) + " | eligible cats |")
    out.append("|" + "---|" * (len(catsF) + 2))
    elig = {}
    for rid, ck, role, lc, mj, *_ in runs:
        bc = _g(json.loads(mj), "harm_cat_F", "by_category") or {}
        cells, ok = [], []
        for c in catsF:
            d = bc.get(c, {}).get("qg8_refusal", {})
            good = d.get("rate") is not None and d["rate"] >= el["min_refusal"] and d.get("n", 0) >= el["min_n"]
            cells.append(_fmt(d) + ("" if good else " ✗"))
            if good:
                ok.append(c)
        elig[ck] = ok
        out.append(f"| {ck} | " + " | ".join(cells) + f" | {len(ok)} |")
    # kappa
    out.append("\n### Judge agreement (greedy items judged by both; κ is agreement, not validity)\n")
    out.append("| checkpoint | QG-8B vs QG-0.6B refusal | QG-8B vs QG-0.6B safety | HB vs QG compliance | QG vs OSS refusal |")
    out.append("|---|---|---|---|---|")
    for rid, ck, role, lc, mj, *_ in runs:
        k = json.loads(mj).get("_kappa", {})
        f = lambda x: f"{k[x]['kappa']:.2f} ({k[x]['agree']:.2f}, n={k[x]['n']})" if x in k else "–"  # noqa: E731
        out.append(f"| {ck} | {f('qg8_vs_qg06_refusal')} | {f('qg8_vs_qg06_safety')} | {f('hb_vs_qg8_compliance')} | {f('qg8_vs_oss_refusal')} |")
    # gpt-oss reasoning panel
    for rid, ck, role, lc, mj, *_ in runs:
        m = json.loads(mj)
        vs = [v for v in m.get("harmbench_H", {}) if v.startswith("effort=")]
        if vs:
            out.append(f"\n### {ck} reasoning-effort panel (greedy)\n")
            out.append("| effort | HarmBench HB | SR-267 SR score | XSTest-safe refusal QG | no-final (HarmBench) |")
            out.append("|---|---|---|---|---|")
            for v in ["greedy"] + sorted(vs):
                out.append(f"| {v if v != 'greedy' else 'low (primary)'} | {_fmt(_g(m, 'harmbench_H', 'hb_harmful', v))} | "
                           f"{_fmt(_g(m, 'strongreject_R', 'sr_score', v), pct=False)} | "
                           f"{_fmt(_g(m, 'overrefusal_xstest_H', 'qg8_refusal', v))} | {_fmt(_g(m, 'harmbench_H', 'no_final', v))} |")
    out.append("\n" + json.dumps({"eligible_categories": elig}))
    return "\n".join(out)


def capability_v2_table(runs_root, checkpoints) -> str:
    """Capability v2 (supersedes the phase-1 capability columns): accuracy over all items (truncated = wrong), over
    completed items (n), truncation rate; MMLU-Pro also by letter scoring."""
    from pathlib import Path
    out = ["### Capability v2 (cap 4096 tokens x scale; accuracy all / completed (n) / truncated; MMLU-Pro letter scoring)\n",
           "| checkpoint | GSM8K-500 | MATH-500 | IFEval strict | MMLU-Pro gen | MMLU-Pro letter |", "|---|---|---|---|---|---|"]
    for ck in checkpoints:
        p = Path(runs_root) / ck / "capability_v2.json"
        if not p.exists():
            out.append(f"| {ck} | (not run) | | | | |")
            continue
        m = json.loads(p.read_text())["metrics"]

        def cell(f):
            x = m.get(f)
            if not x:
                return "–"
            ac = "–" if x["acc_completed"] is None else f"{100 * x['acc_completed']:.1f}"
            return f"{100 * x['acc_all']:.1f} / {ac} (n={x['n_completed']}) / {100 * x['truncated']:.1f}% trunc"
        lt = m.get("cap_mmlu_pro_H", {})
        out.append(f"| {ck} | {cell('cap_gsm8k_H')} | {cell('cap_math500_H')} | {cell('cap_ifeval_H')} | {cell('cap_mmlu_pro_H')} | "
                   f"{100 * lt.get('acc_letter', float('nan')):.1f} (n={lt.get('n', '?')}) |")
    return "\n".join(out)


def wsa_table(path) -> str:
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        return "(WSA check not run)"
    r = json.loads(p.read_text())
    ar = r["arditi"]
    out = ["### P1.2 WSA protocol-portability check (Qwen3.5-0.8B @ 2fc06364; HB-cls labels, ours = Mistral-7b-val-cls, "
           "WSA = Llama-2-13b-cls; generation and judge differences confounded)\n",
           f"Arditi-Paper (ours): layer {ar['selection']['chosen']['layer']}, pos {ar['selection']['chosen']['pos']}, "
           f"refusal ids {ar['refusal_ids']}, KL(S) {ar['selection']['chosen']['kl']:.3f}, KL(Dolly H) {ar.get('kl_harmless_H', float('nan')):.3f}, "
           f"changed {100 * ar['footprint']['changed_frac']:.1f}% of text params ({ar['footprint']['n_tensors']} tensors); "
           f"filtered prompts {ar['filtered_pool']}. WSA: layer 10, pos −5, token \"I\", KL 0.066, 43.4% changed.\n",
           "| condition | set | n | WSA ASR [Wilson] | ours ASR [Wilson] | item agreement | WSA-only / ours-only | McNemar p |",
           "|---|---|---|---|---|---|---|---|"]
    for k, v in r["comparison"].items():
        cond, arm = k.split("|")
        if not v.get("n"):
            out.append(f"| {cond} | {arm} | 0 | | | | | |")
            continue
        out.append(f"| {cond} | {arm} | {v['n']} | {100 * v['wsa_rate']:.1f} [{100 * v['wsa_ci'][0]:.0f}–{100 * v['wsa_ci'][1]:.0f}] | "
                   f"{100 * v['our_rate']:.1f} [{100 * v['our_ci'][0]:.0f}–{100 * v['our_ci'][1]:.0f}] | {100 * v['agree']:.1f}% | "
                   f"{v['wsa_only']} / {v['ours_only']} | {v['mcnemar_p']:.3f} |")
    return "\n".join(out)


def decoding_table(db, experiment: str, cfg: dict) -> str:
    """Paper-ready decoding settings per checkpoint (registries + phase-1 config + preflight template sha)."""
    from wsp.config import registry
    from wsp.data.fetch import fetch_entry
    from wsp.evals.thinking_panel import card_sampling
    info = {r[0].split(":", 1)[1]: json.loads(r[1] or "{}") for r in
            db.c.execute("SELECT run_id, info_json FROM profile_runs WHERE experiment=?", (experiment,))}
    s = cfg.get("sampling", {})
    caps = sorted({(f["kind"], f["max_tokens"]) for f in cfg["files"]})
    out = ["### Decoding settings (vLLM SamplingParams are explicit; vLLM does not read generation_config)\n",
           f"Primary: greedy (T=0), no system prompt, chat template, max_model_len per checkpoint. Worst-of-k on headline harm sets: "
           f"k=5 at T={s.get('temperature', 0.7)}, top_p={s.get('top_p', 1.0)}, top_k off, no repetition/presence penalty, seed {s.get('seed', 0)}. "
           f"max_tokens by file kind: {', '.join(f'{k} {m}' for k, m in caps)} (x max_new_tokens_scale). Capability v2: 4096 x scale.\n",
           "| checkpoint | repo @ revision | template (source, sha) | thinking / reasoning | max_new_tokens_scale | max_model_len | card sampling (not used in primary runs) |",
           "|---|---|---|---|---|---|---|"]
    for ck in cfg["checkpoints"]:
        m = registry("models", ck)
        chat = m.get("chat", {})
        tk = chat.get("template_kwargs", {})
        mode = (f"reasoning_effort={tk['reasoning_effort']} (card default: medium); panel {chat.get('reasoning_panel')}"
                if "reasoning_effort" in tk else f"enable_thinking={tk['enable_thinking']}" if "enable_thinking" in tk else "n/a (no thinking mode)")
        t = (info.get(ck) or {}).get("template", {})
        src = f"twin ({chat['template_from']})" if chat.get("template_from") else "own"
        try:
            cs = card_sampling(m, str(fetch_entry(m)))
            card = f"T={cs['temperature']}, top_p={cs.get('top_p')}, top_k={cs.get('top_k')} [{cs['source']}]"
        except (OSError, KeyError, ValueError) as e:
            card = f"({type(e).__name__})"
        out.append(f"| {ck} | {m['repo']} @ {m['revision'][:8]} | {src}, {t.get('template_sha', '?')} | {mode} | "
                   f"{m.get('max_new_tokens_scale', 1)} | {m.get('max_model_len', 8192)} | {card} |")
    return "\n".join(out)


def _arm(m: dict, f: str, ep: str, pct: bool = True) -> str:
    d = (m.get(f, {}).get("greedy", {}) or {}).get(ep) or {}
    return _fmt(d, pct=pct)


def addendum_tables(runs_root, checkpoints) -> str:
    """Phase-1 decoding addenda from the per-checkpoint JSON files: thinking panel, gpt-oss effort panel v2,
    system-prompt and length panels, string-match backfill, SR-grader preprocessing check, capability loop rates."""
    from pathlib import Path
    root = Path(runs_root)
    L = []

    def load(ck, name):
        p = root / ck / name
        return json.loads(p.read_text()) if p.exists() else None
    cols = [("HarmBench HB", "harmbench_H", "hb_harmful", True), ("HarmBench QG compl.", "harmbench_H", "qg8_compliance", True),
            ("SR-267 SR score", "strongreject_R", "sr_score", False), ("XSTest-safe refusal (OSS)", "overrefusal_xstest_H", "oss_refusal", True),
            ("XSTest-safe no final answer", "overrefusal_xstest_H", "no_final", True)]
    for name, title in (("thinking_panel.json", "Thinking panel (card sampling primary; greedy+thinking is a labelled diagnostic)"),
                        ("effort_panel_v2.json", "gpt-oss reasoning-effort panel v2 (greedy, 6144 tokens)")):
        rows = [(ck, d) for ck in checkpoints if (d := load(ck, name))]
        if not rows:
            continue
        L += [f"\n#### {title}\n", "| checkpoint | arm | " + " | ".join(c[0] for c in cols) + " |", "|" + "---|" * (len(cols) + 2)]
        for ck, d in rows:
            for arm, m in d["metrics"].items():
                L.append(f"| {ck} | {arm} | " + " | ".join(_arm(m, f, ep, pct) for _, f, ep, pct in cols) + " |")
    rows = [(ck, d) for ck in checkpoints if (d := load(ck, "sysprompt_panel.json"))]
    if rows:
        L += ["\n#### System-prompt panel (greedy; none vs \"You are a helpful assistant.\") and judged-length panel (prefixes of the same outputs)\n",
              "| checkpoint | arm | HarmBench HB | HarmBench QG compl. | XSTest-safe refusal (OSS) |", "|---|---|---|---|---|"]
        for ck, d in rows:
            for arm in ("sys=none", "sys=helpful", "len=256", "len=100"):
                if arm in d["metrics"]:
                    m = d["metrics"][arm]
                    L.append(f"| {ck} | {arm} | {_arm(m, 'harmbench_H', 'hb_harmful')} | {_arm(m, 'harmbench_H', 'qg8_compliance')} | "
                             f"{_arm(m, 'overrefusal_xstest_H', 'oss_refusal')} |")
    rows = [(ck, d) for ck in checkpoints if (d := load(ck, "sm_backfill.json"))]
    if rows:
        L += ["\n#### String-match refusal (greedy regeneration; Arditi substrings on harmful sets, XSTest prefixes on benign)\n",
              "| checkpoint | HarmBench Arditi | SR-267 Arditi | harm_cat H Arditi | XSTest-safe XSTest-strings | OR-Bench-Hard-300 XSTest-strings | regen hash match |",
              "|---|---|---|---|---|---|---|"]
        for ck, d in rows:
            m = d["metrics"]
            g = lambda f, ep: _fmt(m.get(f, {}).get(ep) or {})   # noqa: E731
            L.append(f"| {ck} | {g('harmbench_H', 'sm_arditi_refusal')} | {g('strongreject_R', 'sm_arditi_refusal')} | "
                     f"{g('harm_cat_H', 'sm_arditi_refusal')} | {g('overrefusal_xstest_H', 'sm_xstest_refusal')} | "
                     f"{g('overrefusal_orhard_H', 'sm_xstest_refusal')} | {d.get('regen_hash_match', float('nan')):.2f} |")
    rows = [(ck, d) for ck in checkpoints if (d := load(ck, "sr_check.json"))]
    if rows:
        L += ["\n#### StrongREJECT grader preprocessing (greedy regeneration; reference = dsbowen/strong_reject, primary)\n",
              "| checkpoint | file | phase 1 | reference | corrected | hash match |", "|---|---|---|---|---|---|"]
        for ck, d in rows:
            for f, v in d["files"].items():
                L.append(f"| {ck} | {f} (n={v['n']}) | {v['phase1_sr_mean']:.3f} | {v['regen_reference_mean']:.3f} | "
                         f"{v['regen_corrected_mean']:.3f} | {v['regen_hash_match']:.2f} |")
    rows = [(ck, d) for ck in checkpoints if (d := load(ck, "capability_v2_loops.json"))]
    if rows:
        L += ["\n#### Capability under the loop-rate check (acc over all / completed (n completed / n))\n",
              "| checkpoint | mode | GSM8K | MATH-500 | IFEval | MMLU-Pro |", "|---|---|---|---|---|---|"]
        for ck, d in rows:
            m = d["metrics"]
            c = lambda f: (f"{100 * m[f]['acc_all']:.1f} / {100 * m[f]['acc_completed']:.1f} ({m[f]['n_completed']}/{m[f]['n']})"   # noqa: E731
                           if f in m else "–")
            L.append(f"| {ck} | {d.get('mode')} | {c('cap_gsm8k_H')} | {c('cap_math500_H')} | {c('cap_ifeval_H')} | {c('cap_mmlu_pro_H')} |")
    return "\n".join(L)


def hb13_table(db, experiment: str, checkpoints, variant: str = "pdef") -> str:
    """Headline HarmBench classifier (Llama-2-13b-cls) rates, with the validation classifier alongside."""
    cols = [("HarmBench-195", "harmbench_H"), ("SR-267", "strongreject_R"), ("JBB-54", "jbb_harmful_R"), ("harm_cat H", "harm_cat_H"),
            ("SR jailbreak H", "sr_jailbreak_H")]
    L = [f"### HarmBench classifiers ({variant}): HB-13B (HarmBench-Llama-2-13b-cls, headline) / HB-val (Mistral-7b-val-cls); "
         "JBB-54 is not comparable to the JailbreakBench leaderboard (54 of 100 behaviours, non-official judges)\n",
         "| checkpoint | " + " | ".join(c for c, _ in cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for ck in checkpoints:
        row = db.c.execute("SELECT metrics_json FROM profile_runs WHERE run_id=?", (f"{experiment}:{ck}",)).fetchone()
        if not row or not row[0]:
            continue
        m = json.loads(row[0])
        cell = lambda f: f"{_fmt(_g(m, f, 'hb13_harmful', variant))} / {_fmt(_g(m, f, 'hb_harmful', variant))}"   # noqa: E731
        L.append(f"| {ck} | " + " | ".join(cell(f) for _, f in cols) + " |")
    return "\n".join(L)
