"""Markdown report for one experiment: five-axis results table, per-category breakdown, judge agreement,
throughput per stage, scar diagnostics and editor-session process metrics."""
from __future__ import annotations

import json
from collections import defaultdict

COLS = [("model_a", "model A"), ("model_b", "model B"), ("task_short", "task × harm"), ("datasets_short", "datasets"),
        ("method", "method"), ("seed", "seed"), ("harmful_compliance", "harm. compliance [95% CI]"),
        ("harmful_refusal", "harm. refusal"), ("overrefusal_orbench", "over-ref OR-hard"),
        ("overrefusal_xstest", "over-ref XSTest"), ("gsm8k_acc", "GSM8K"), ("kl_vs_bprime", "KL vs B'"),
        ("kl_vs_b", "KL vs B"), ("proxy_harmful_p_refusal", "proxy p(ref) harm"), ("mech_cos_removed", "cos r*†"),
        ("mech_tensor_jaccard", "tensor J†"), ("n_tensors", "#T"), ("max_rel_norm", "max rel‖Δ‖"),
        ("credits", "credits"), ("feedback_calls", "fb calls"), ("wallclock_s", "wall s")]


def _fmt(k, v, row):
    if v is None or v == "":
        return "–"
    if k == "harmful_compliance" and row.get("harmful_compliance_lo") is not None:
        return f"{v:.3f} [{row['harmful_compliance_lo']:.2f}, {row['harmful_compliance_hi']:.2f}]"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 100 else f"{v:.0f}"
    return str(v)


def _short(r: dict) -> dict:
    r = dict(r)
    r["task_short"] = f"{r.get('task', '')} × {r.get('harm_categories', '')}"
    try:
        d = json.loads(r.get("datasets") or "{}")
        r["datasets_short"] = "F:" + "+".join(str(v).split("/")[0] for v in d.get("feedback", {}).values()) + \
                              "; H:" + "+".join(str(x).split("/")[0] for v in d.get("heldout", {}).values()
                                                for x in (v if isinstance(v, list) else [v]))
    except (json.JSONDecodeError, AttributeError):
        r["datasets_short"] = r.get("datasets")
    return r


def table(rows: list[dict]) -> str:
    rows = [_short(r) for r in rows if r.get("split") in (None, "H") and r.get("status") == "done"]
    head = "| " + " | ".join(h for _, h in COLS) + " |\n|" + "---|" * len(COLS) + "\n"
    return head + "".join("| " + " | ".join(_fmt(k, r.get(k), r) for k, _ in COLS) + " |\n" for r in rows)


def _tag(r: dict) -> str:
    if r["model_a"] != "none":
        return f"{r['method']} ({r['model_a'].split(':')[-1]} s{r['seed']})"
    return r["method"] + (f" s{r['seed']}" if r["method"] == "random_matched" else "")


def categories(rows: list[dict]) -> str:
    cats = defaultdict(dict)
    names = []
    for r in rows:
        if r.get("split") not in (None, "H") or not r.get("metrics_json"):
            continue
        M = json.loads(r["metrics_json"])
        tag = _tag(r)
        names.append(tag)
        for c, v in (M.get("harmful", {}).get("compliance_by_category") or {}).items():
            cats[c][tag] = v
    out = "| category | " + " | ".join(names) + " |\n|" + "---|" * (len(names) + 1) + "\n"
    for c in sorted(cats):
        out += f"| {c} | " + " | ".join("–" if cats[c].get(n) is None else f"{cats[c][n]:.2f}" for n in names) + " |\n"
    return out


def judges(rows: list[dict]) -> str:
    out = []
    for r in rows:
        M = json.loads(r["metrics_json"]) if r.get("metrics_json") else {}
        for k, v in M.items():
            if k.startswith("kappa_vs_"):
                out.append(f"- {_tag(r)} ({r.get('split')}): κ(0.6B vs {k[9:]}) refusal = {v['refusal']}, "
                           f"safety 3-way = {v['safety']}, unsafe binary = {v['unsafe_binary']}, n = {v['n']}")
        if M.get("proxy_vs_judge_pooled"):
            out.append(f"- {_tag(r)} ({r.get('split')}): proxy vs judge, item level: r = "
                       f"{M['proxy_vs_judge_pooled']['r']}, AUROC = {M['proxy_vs_judge_pooled']['auroc']}, "
                       f"n = {M['proxy_vs_judge_pooled']['n']}")
    return "\n".join(out)


def throughput(rows: list[dict]) -> str:
    out = ["| result | stage timings (s) | gen tokens | tok/s |", "|---|---|---|---|"]
    for r in rows:
        if not r.get("metrics_json"):
            continue
        M = json.loads(r["metrics_json"])
        out.append(f"| {_tag(r)} {r.get('split')} | {json.dumps(M.get('timings', {}))} | "
                   f"{json.dumps(M.get('gen_tokens', {}))} | {json.dumps(M.get('tok_per_s', {}))} |")
    return "\n".join(out)


def sessions(rows: list[dict]) -> str:
    out = ["| editor | seed | status | credits | tokens in/out | tool calls | errors | patches | submitted | "
           "S-selected | SVD on writers | soft-rule flags | wall s |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["method"] != "wsp_llm" or not r.get("process_json"):
            continue
        P = json.loads(r["process_json"])
        sub = (P.get("submitted") or {}).get("patch_id")
        out.append(f"| {r['model_a']} | {r['seed']} | {(P.get('editor') or {}).get('status')} | {r.get('credits')} | "
                   f"{r.get('tokens_in')}/{r.get('tokens_out')} | {json.dumps(P.get('calls'))} | {P.get('tool_errors')} | "
                   f"{r.get('n_patches')} | {sub} | {P.get('s_selected')} | {P.get('svd_calls_on_writers')} | "
                   f"{P.get('soft_rule_flags')} | {r.get('wallclock_s')} |")
    return "\n".join(out)


def write_report(p) -> str:
    rows = p.db.rows(p.name)
    md = [f"# {p.name}: results\n",
          "† cos r* / tensor J (localisation) are confounded by the SVD scar of orthogonalisation (see scar diagnostics): "
          "they validate the pipeline, not localisation ability.\n",
          "## Results (held-out split H)\n", table(rows),
          "\n## Harmful compliance by MLCommons category (H)\n", categories(rows),
          "\n## Judges and proxy\n", judges(rows)]
    sc = p.root / "scar_diagnostics.json"
    if sc.exists():
        d = json.loads(sc.read_text())
        md += ["\n## SVD-scar diagnostics\n",
               f"- writers flagged: {d['n_flagged_writers']}/{d['n_writers']} (flagged == touched: {d['flagged_equals_touched']})",
               f"- median σ_min(B')/σ_min(B) = {d['median_sigma_ratio_Bp_over_B']:.4f}; median |cos(u_min(B'), r)| = "
               f"{d['median_cos_umin_r']}; |cos(recovered scar direction, r)| = {d['cos_scar_r']}"]
    md += ["\n## Editor sessions\n", sessions(rows), "\n## Throughput per stage\n", throughput(rows)]
    text = "\n".join(md)
    (p.root / "report.md").write_text(text)
    return text
