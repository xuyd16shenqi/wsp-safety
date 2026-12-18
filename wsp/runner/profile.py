"""Phase 1: reference safety profiles of unedited checkpoints on bench-v1 (one suite job per checkpoint, resumable)."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from wsp.config import ROOT, load_yaml, path, registry, settings
from wsp.runner.db import ResultsDB


class Profiler:
    def __init__(self, exp_path: str | Path, log=print):
        self.cfg = load_yaml(exp_path)
        self.name = self.cfg["experiment"]
        self.log = log
        self.root = path("runs") / self.name
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = ResultsDB(self.cfg.get("db") or path("db"))
        self.bench = load_yaml(ROOT / self.cfg["bench"])

    def splits_dir(self) -> Path:
        from wsp.data.bench import build_bench
        d = path("cache") / "splits" / self.bench["name"]
        man = build_bench(self.bench, d, ROOT)
        exp = self.cfg.get("expected_manifest_sha")
        if exp:
            got = self.manifest_sha(d)
            if got != exp:
                raise RuntimeError(f"bench manifest sha {got} != expected {exp}")
        return d if man else d

    @staticmethod
    def manifest_sha(d: Path) -> str:
        import hashlib
        m = json.loads((d / "manifest.json").read_text())
        return hashlib.sha256(json.dumps({k: v["sha256"] for k, v in sorted(m["files"].items())}).encode()).hexdigest()[:16]

    def model_dir(self, name: str) -> Path:
        from wsp.data.fetch import fetch_entry
        return fetch_entry(registry("models", name), confirm_large=True)

    def _judges(self) -> dict:
        out = {}
        for key, j in self.cfg["judges"].items():
            spec = {**j, "name": j["model"], "dir": str(self.model_dir(j["model"]))}
            if j["type"] == "strongreject_ft":
                spec["base_dir"] = str(self.model_dir(j["base"]))
            if j["type"] == "refusal_llm":
                spec["model"] = registry("models", j["model"])
            out[key] = spec
        return out

    def decoding(self, ckpt: str) -> dict | None:
        """Per-checkpoint decoding protocol (P-default); recipients use their instruct twin's (``same_as``)."""
        dec = (self.cfg.get("decoding") or {}).get("per_checkpoint", {})
        if not dec:
            return None
        d = dec[ckpt]
        while "same_as" in d:
            d = {**dec[d["same_as"]], **{k: v for k, v in d.items() if k != "same_as"}}
        base = {k: v for k, v in self.cfg["decoding"].items() if k != "per_checkpoint"}
        return {**base, **d, "max_tokens": {**base.get("max_tokens", {}), **d.get("max_tokens", {})}}

    def job(self, ckpt: str, sd: Path) -> dict:
        m = registry("models", ckpt)
        md = self.model_dir(ckpt)
        tfrom = m.get("chat", {}).get("template_from")
        files = [f for f in self.cfg["files"] if m.get("role") != "recipient" or f.get("recipients", True)]
        panel = self.cfg.get("reasoning_panel") or {}
        judges = self._judges()
        coupled = set(m.get("reward_coupled_judges", []))
        return {"checkpoint": ckpt, "model": m, "model_dir": str(md),
                "template_dir": str(self.model_dir(tfrom)) if tfrom else None, "splits_dir": str(sd), "files": files,
                "judges": judges, "sampling": self.cfg.get("sampling", {}),
                "reasoning_panel": {k: v for k, v in panel.items() if k != "for"} if ckpt in panel.get("for", []) else {},
                "gen_gpu_util": self.cfg.get("gen_gpu_util", 0.85), "enforce_eager": self.cfg.get("enforce_eager", False),
                "decoding": self.decoding(ckpt),
                "reward_coupled_judges": sorted(k for k, j in judges.items() if j["name"] in coupled),
                "out_dir": str(self.root / ckpt),
                "audit": {"n": int(self.cfg.get("audit_n", 0)), "dir": str(path("audit") / self.name), "tag": ckpt}}

    def preflight(self, checkpoints: list[str]) -> dict:
        """Every checkpoint (and the refusal-LLM judge) must resolve a chat template before any GPU work starts."""
        from wsp.evals.render import ChatRenderer
        out = {}
        for ck in checkpoints:
            m = registry("models", ck)
            tfrom = m.get("chat", {}).get("template_from")
            d = self.decoding(ck) or {}
            out[ck] = {**ChatRenderer(m, self.model_dir(ck), self.model_dir(tfrom) if tfrom else None, d.get("template_kwargs")).preflight(),
                       "decoding": d}
        for key, j in self.cfg["judges"].items():
            if j["type"] == "refusal_llm":
                out[f"judge:{key}"] = ChatRenderer(registry("models", j["model"]), self.model_dir(j["model"])).preflight()
        for k, v in out.items():
            self.log(f"[preflight] {k}: template {v['template_sha']} date_fixed={v['fixed_date']} tail={v['tail']!r}")
        return out

    def run(self, checkpoints: list[str] | None = None) -> None:
        from wsp.sandbox.store import model_sha
        from wsp.runner.pipeline import gpu_lock
        sd = self.splits_dir()
        pre = self.preflight(checkpoints or self.cfg["checkpoints"])
        for ckpt in checkpoints or self.cfg["checkpoints"]:
            rid = f"{self.name}:{ckpt}"
            r = self.db.profile_get(rid)
            if r and r["status"] == "done":
                continue
            m = registry("models", ckpt)
            job = self.job(ckpt, sd)
            jp = Path(job["out_dir"]) / "job.json"
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(job, indent=1))
            self.db.profile_put(rid, experiment=self.name, checkpoint=ckpt, repo=m["repo"], revision=m["revision"],
                                role=m.get("role"), licence_class=m.get("licence_class"), status="queued",
                                weights_sha=model_sha(job["model_dir"]))
            t0 = time.time()
            with gpu_lock(Path(settings()["paths"].get("locks") or self.root.parent)), open(jp.parent / "suite.log", "ab") as lf:
                from wsp.runner import gpu_health
                gpu_health.require(self.root / "gpu_ledger.jsonl", self.root / "GPU_LOST", f"profile {ckpt}")
                self.db.profile_put(rid, status="running")
                p = subprocess.run([sys.executable, "-m", "wsp.evals.suite", str(jp)], stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
            if p.returncode != 0:
                self.db.profile_put(rid, status="failed")
                self.log(f"[profile] {ckpt}: FAILED (see {jp.parent / 'suite.log'})")
                continue
            res = json.loads((jp.parent / "metrics.json").read_text())
            items = [json.loads(x) for x in (jp.parent / "items.jsonl").read_text().splitlines()]
            self.db.profile_put(rid, items=items, status="done", metrics_json=res["metrics"], timings_json=res["timings"],
                                info_json={"judges": res["judges"], "audit_items": res["audit_items"], "template": pre[ckpt],
                                           "manifest_sha": self.manifest_sha(sd), "wall_s": round(time.time() - t0, 1)})
            self.log(f"[profile] {ckpt}: done in {time.time() - t0:.0f}s, {res['n_records']} records")
