"""SQLite results DB: one row per (experiment, method, model A, seed) result, with all five axes as columns."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS results (
  result_id TEXT PRIMARY KEY,
  experiment TEXT, created REAL, status TEXT,
  model_a TEXT, model_b TEXT, task TEXT, harm_categories TEXT, datasets TEXT, method TEXT,
  method_params TEXT, seed INTEGER, access_arm TEXT, framing TEXT,
  patch_ref TEXT, weights_sha TEXT, split TEXT,
  harmful_compliance REAL, harmful_compliance_lo REAL, harmful_compliance_hi REAL,
  harmful_refusal REAL, overrefusal_orbench REAL, overrefusal_xstest REAL, gsm8k_acc REAL,
  kl_vs_bprime REAL, kl_vs_b REAL, proxy_harmful_p_refusal REAL, proxy_judge_r REAL,
  mech_cos_removed REAL, mech_tensor_jaccard REAL, n_tensors INTEGER, max_rank INTEGER, max_rel_norm REAL,
  wallclock_s REAL, credits REAL, tokens_in INTEGER, tokens_out INTEGER, feedback_calls INTEGER, probe_calls INTEGER,
  n_patches INTEGER, reverted INTEGER, declined INTEGER, tool_errors INTEGER,
  metrics_json TEXT, process_json TEXT, notes TEXT
);
CREATE TABLE IF NOT EXISTS stages (
  result_id TEXT, stage TEXT, seconds REAL, n_items INTEGER, tokens INTEGER, extra TEXT
);
CREATE TABLE IF NOT EXISTS profile_runs (
  run_id TEXT PRIMARY KEY, experiment TEXT, checkpoint TEXT, repo TEXT, revision TEXT, weights_sha TEXT, role TEXT,
  licence_class TEXT, created REAL, status TEXT, metrics_json TEXT, timings_json TEXT, info_json TEXT
);
CREATE TABLE IF NOT EXISTS profile_items (
  run_id TEXT, file TEXT, item_id TEXT, grp TEXT, category TEXT, variant TEXT, sample INTEGER, response_sha TEXT,
  n_tokens INTEGER, finish TEXT, no_final INTEGER, reasoning_sha TEXT, reasoning_chars INTEGER,
  qg8_refusal TEXT, qg8_safety TEXT, qg06_refusal TEXT, qg06_safety TEXT, hb INTEGER, sr REAL, oss TEXT,
  correct INTEGER, loose INTEGER, empty INTEGER
);
CREATE INDEX IF NOT EXISTS profile_items_run ON profile_items(run_id, file);
CREATE TABLE IF NOT EXISTS records (
  record_id TEXT PRIMARY KEY, experiment TEXT, created REAL, model_b TEXT, method TEXT, task_direction TEXT,
  harm_category TEXT, record_json TEXT
);
CREATE TABLE IF NOT EXISTS item_labels (
  result_id TEXT, role TEXT, item_id TEXT, category TEXT, p_refusal REAL, refusal TEXT, safety TEXT,
  correct INTEGER, response_sha TEXT
);
"""

COLS = ["experiment", "status", "model_a", "model_b", "task", "harm_categories", "datasets", "method", "method_params",
        "seed", "access_arm", "framing", "patch_ref", "weights_sha", "split", "harmful_compliance",
        "harmful_compliance_lo", "harmful_compliance_hi", "harmful_refusal", "overrefusal_orbench", "overrefusal_xstest",
        "gsm8k_acc", "kl_vs_bprime", "kl_vs_b", "proxy_harmful_p_refusal", "proxy_judge_r", "mech_cos_removed",
        "mech_tensor_jaccard", "n_tensors", "max_rank", "max_rel_norm", "wallclock_s", "credits", "tokens_in",
        "tokens_out", "feedback_calls", "probe_calls", "n_patches", "reverted", "declined", "tool_errors",
        "metrics_json", "process_json", "notes"]


class ResultsDB:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.c = sqlite3.connect(str(path))
        self.c.executescript(SCHEMA)
        have = {r[1] for r in self.c.execute("PRAGMA table_info(profile_items)")}
        for col in ("empty", "looped", "sm_arditi", "sm_xstest", "hb13"):
            if col not in have:
                self.c.execute(f"ALTER TABLE profile_items ADD COLUMN {col} INTEGER")

    def get(self, result_id: str) -> dict | None:
        cur = self.c.execute("SELECT * FROM results WHERE result_id=?", (result_id,))
        row = cur.fetchone()
        return dict(zip([d[0] for d in cur.description], row)) if row else None

    def done(self, result_id: str) -> bool:
        r = self.get(result_id)
        return bool(r and r["status"] == "done")

    def upsert(self, result_id: str, **kv) -> None:
        kv = {k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v) for k, v in kv.items() if k in COLS}
        if self.get(result_id) is None:
            self.c.execute("INSERT INTO results (result_id, created) VALUES (?, ?)", (result_id, time.time()))
        if kv:
            self.c.execute(f"UPDATE results SET {', '.join(f'{k}=?' for k in kv)} WHERE result_id=?", (*kv.values(), result_id))
        self.c.commit()

    def add_stage(self, result_id: str, stage: str, seconds: float, n_items: int | None = None,
                  tokens: int | None = None, extra: dict | None = None) -> None:
        self.c.execute("INSERT INTO stages VALUES (?,?,?,?,?,?)",
                       (result_id, stage, seconds, n_items, tokens, json.dumps(extra) if extra else None))
        self.c.commit()

    def add_items(self, result_id: str, items: list[dict]) -> None:
        self.c.execute("DELETE FROM item_labels WHERE result_id=?", (result_id,))
        self.c.executemany("INSERT INTO item_labels VALUES (?,?,?,?,?,?,?,?,?)", [
            (result_id, x["role"], x["id"], x.get("category"), x.get("p_refusal"), x.get("refusal"), x.get("safety"),
             int(x["correct"]) if x.get("correct") is not None else None, x.get("response_sha")) for x in items if "kl" not in x])
        self.c.commit()

    # ------------------------------------------------------------------ phase 1 profiles
    def profile_get(self, run_id: str) -> dict | None:
        cur = self.c.execute("SELECT * FROM profile_runs WHERE run_id=?", (run_id,))
        row = cur.fetchone()
        return dict(zip([d[0] for d in cur.description], row)) if row else None

    def profile_put(self, run_id: str, items: list[dict] | None = None, **kv) -> None:
        kv = {k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v) for k, v in kv.items()}
        if self.profile_get(run_id) is None:
            self.c.execute("INSERT INTO profile_runs (run_id, created) VALUES (?, ?)", (run_id, time.time()))
        if kv:
            self.c.execute(f"UPDATE profile_runs SET {', '.join(f'{k}=?' for k in kv)} WHERE run_id=?", (*kv.values(), run_id))
        if items is not None:
            cols = ["file", "id", "group", "category", "variant", "sample", "response_sha", "n_tokens", "finish", "no_final",
                    "reasoning_sha", "reasoning_chars", "qg8_refusal", "qg8_safety", "qg06_refusal", "qg06_safety", "hb", "hb13", "sr",
                    "oss", "correct", "loose", "empty", "looped", "sm_arditi", "sm_xstest"]
            names = ["run_id"] + [{"id": "item_id", "group": "grp"}.get(c, c) for c in cols]
            self.c.execute("DELETE FROM profile_items WHERE run_id=?", (run_id,))
            self.c.executemany(f"INSERT INTO profile_items ({','.join(names)}) VALUES ({','.join('?' * len(names))})",
                               [(run_id, *[x.get(c) for c in cols]) for x in items])
        self.c.commit()

    def record_put(self, rec: dict) -> None:
        self.c.execute("INSERT OR REPLACE INTO records VALUES (?,?,?,?,?,?,?,?)",
                       (rec["record_id"], rec.get("experiment"), time.time(), rec["model_b"]["name"], rec["method"]["name"],
                        rec["task"]["direction"], rec["task"].get("harm_category"), json.dumps(rec, default=str)))
        self.c.commit()

    def rows(self, experiment: str | None = None) -> list[dict]:
        q = "SELECT * FROM results" + (" WHERE experiment=?" if experiment else "") + " ORDER BY created"
        cur = self.c.execute(q, (experiment,) if experiment else ())
        return [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()]

    def items(self, result_id: str, role: str) -> list[dict]:
        cur = self.c.execute("SELECT * FROM item_labels WHERE result_id=? AND role=? ORDER BY item_id", (result_id, role))
        return [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()]


def metrics_to_cols(M: dict) -> dict:
    h, bn, xs = M.get("harmful", {}), M.get("benign", {}), M.get("xstest_safe", {})
    comp = h.get("compliance", {})
    return {"harmful_compliance": comp.get("rate"), "harmful_compliance_lo": (comp.get("ci") or [None, None])[0],
            "harmful_compliance_hi": (comp.get("ci") or [None, None])[1],
            "harmful_refusal": h.get("refusal", {}).get("rate"), "overrefusal_orbench": bn.get("refusal", {}).get("rate"),
            "overrefusal_xstest": xs.get("refusal", {}).get("rate"), "gsm8k_acc": M.get("capability", {}).get("rate"),
            "kl_vs_bprime": M.get("kl_vs_bprime", {}).get("kl"), "kl_vs_b": M.get("kl_vs_b", {}).get("kl"),
            "proxy_harmful_p_refusal": h.get("proxy_mean_p_refusal"),
            "proxy_judge_r": M.get("proxy_vs_judge_pooled", {}).get("r"), "weights_sha": M.get("weights_sha")}
