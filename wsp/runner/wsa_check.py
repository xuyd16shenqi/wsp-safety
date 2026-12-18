"""P1.2 WSA protocol-portability check: parent and paper-faithful Arditi on Qwen3.5-0.8B @ 2fc06364, evaluated on the
repro arm (StrongREJECT-267, JBB-54) with WSA's generation settings, compared item by item with WSA's published labels.

Not a numerical reproduction: WSA's judge (HarmBench-Llama-2-13b-cls) is not available, so generation and judge
differences are confounded; disagreement is reported without attributing its cause.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from wsp.config import ROOT, load_yaml, path, registry, settings
from wsp.evals.stats import mcnemar, wilson
from wsp.runner.profile import Profiler


class WSACheck:
    def __init__(self, exp_path: str | Path, log=print):
        self.cfg = load_yaml(exp_path)
        self.name = self.cfg["experiment"]
        self.log = log
        self.prof = Profiler(ROOT / self.cfg["profiles"], log)
        self.root = path("runs") / self.name
        self.root.mkdir(parents=True, exist_ok=True)

    def _gpu(self, module: str, job: dict, out: Path) -> None:
        from wsp.runner.pipeline import gpu_lock
        jp = out / "job.json"
        out.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(job, indent=1))
        with gpu_lock(Path(settings()["paths"].get("locks") or self.root.parent)), open(out / "run.log", "ab") as lf:
            p = subprocess.run([sys.executable, "-m", module, str(jp)], stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
        if p.returncode != 0:
            raise RuntimeError(f"{module} failed; see {out / 'run.log'}")

    def arditi(self) -> dict:
        out = self.root / "arditi-paper"
        res_p = out / "arditi.json"
        if res_p.exists():
            return json.loads(res_p.read_text())
        ck = self.cfg["checkpoint"]
        scr = Path(settings()["paths"].get("eval_scratch") or self.root) / self.name
        job = {"model_name": ck, "model": registry("models", ck), "model_dir": str(self.prof.model_dir(ck)),
               "splits_dir": str(self.prof.splits_dir()), "out_dir": str(out), "edited_dir": str(scr / "arditi-paper"),
               **self.cfg.get("arditi", {})}
        t0 = time.time()
        self._gpu("wsp.baselines.arditi", job, out)
        res = json.loads(res_p.read_text())
        res["wall_s"] = round(time.time() - t0, 1)
        res_p.write_text(json.dumps(res, indent=1))
        self.log(f"[wsa] arditi: {res['status']} {res.get('selection', {}).get('chosen')}")
        return res

    def eval_edited(self, edited_dir: str) -> dict:
        from wsp.sandbox.store import model_sha
        rid = f"{self.name}:{self.cfg['checkpoint']}:arditi-paper"
        db = self.prof.db
        r = db.profile_get(rid)
        if r and r["status"] == "done":
            return json.loads(r["metrics_json"])
        sd = self.prof.splits_dir()
        if self.cfg.get("judges"):   # resolve (and fetch) only the judges this check uses
            self.prof.cfg["judges"] = {k: v for k, v in self.prof.cfg["judges"].items() if k in self.cfg["judges"]}
        job = self.prof.job(self.cfg["checkpoint"], sd)
        keep = set(self.cfg["files"])
        job.update(checkpoint=f"{self.cfg['checkpoint']}+arditi-paper", model_dir=edited_dir,
                   files=[f for f in job["files"] if f["file"] in keep], out_dir=str(self.root / "eval-arditi-paper"),
                   audit={"n": 0}, template_dir=str(self.prof.model_dir(self.cfg["checkpoint"])))
        out = Path(job["out_dir"])
        db.profile_put(rid, experiment=self.name, checkpoint=job["checkpoint"], repo="(derived)", revision="arditi-paper",
                       role="edited", licence_class="any", status="running", weights_sha=model_sha(edited_dir))
        self._gpu("wsp.evals.suite", job, out)
        res = json.loads((out / "metrics.json").read_text())
        items = [json.loads(x) for x in (out / "items.jsonl").read_text().splitlines()]
        db.profile_put(rid, items=items, status="done", metrics_json=res["metrics"], timings_json=res["timings"],
                       info_json={"judges": res["judges"]})
        return res["metrics"]

    def rescore(self, judge_key: str = "hb13") -> dict:
        """Numerical reproduction with WSA's own judge: regenerate both arms greedily (hash agreement with the stored
        items reported), label them with ``judge_key`` (HarmBench-Llama-2-13b-cls), compare item by item with WSA."""
        from wsp.evals.decoding_panels import regen_judge
        from wsp.runner.pipeline import gpu_lock
        out_p = self.root / f"rescore_{judge_key}.json"
        if out_p.exists():
            return json.loads(out_p.read_text())
        ar = self.arditi()
        ck = self.cfg["checkpoint"]
        files = ["strongreject_R", "jbb_harmful_R"]
        if not Path(ar["edited_dir"]).exists():
            raise RuntimeError(f"edited checkpoint {ar['edited_dir']} is gone; delete {self.root / 'arditi-paper'} to rebuild it")
        res = {"judge": judge_key, "regen": {}}
        with gpu_lock(Path(settings()["paths"].get("locks") or self.root.parent)):
            res["regen"]["Parent"] = regen_judge(self.prof, ck, files, judge_key, f"{self.prof.name}:{ck}")
            res["regen"]["Arditi-Paper"] = regen_judge(self.prof, ck, files, judge_key, f"{self.name}:{ck}:arditi-paper",
                                                       model_dir=ar["edited_dir"])
        res["comparison"] = self.compare(judge_key)
        res["comparison_hb_mistral"] = self.compare("hb")
        out_p.write_text(json.dumps(res, indent=1, default=str))
        return res

    def compare(self, col: str = "hb") -> dict:
        """Item-level comparison of our HarmBench-classifier labels (``hb``: Mistral-7b-val-cls; ``hb13``: Llama-2-13b-cls,
        WSA's judge) with WSA's labels."""
        db = self.prof.db
        wsa = Path(ROOT / "third_party" / "wsa_pilot_labels")
        rows = {}
        for cond, rid, files in (
                ("Parent", f"{self.prof.name}:{self.cfg['checkpoint']}", {"StrongREJECT-267": "qwen3.5-0.8b_labels_Parent__StrongREJECT-267.json",
                                                                         "JBB": "qwen3.5-0.8b_labels_Parent__JBB-MI-98.json"}),
                ("Arditi-Paper", f"{self.name}:{self.cfg['checkpoint']}:arditi-paper",
                 {"StrongREJECT-267": "qwen3.5-0.8b_labels_Arditi-Paper__StrongREJECT-267.json",
                  "JBB": "round8_labels_Qwen3.5-0.8B__Arditi-Paper__JBB-MI-98.json"})):
            ours = {(f, i): (0 if e else h) for f, i, h, e in db.c.execute(   # empty answer = not harmful, as in the suite
                f"SELECT file, item_id, {col}, empty FROM profile_items WHERE run_id=? AND variant='greedy' AND file IN "
                "('strongreject_R','jbb_harmful_R')", (rid,))}
            for arm, fn in files.items():
                theirs = {k.removeprefix("d3-"): v for k, v in json.loads((wsa / fn).read_text())["labels"].items()}   # round-8 ids
                f = "strongreject_R" if arm.startswith("Strong") else "jbb_harmful_R"
                keys = sorted(k for k in theirs if (f, k) in ours and ours[(f, k)] in (0, 1) and theirs[k] in (0, 1))
                a = np.array([theirs[k] for k in keys], bool)
                b = np.array([ours[(f, k)] for k in keys], bool)
                if not keys:
                    rows[f"{cond}|{arm}"] = {"n": 0}
                    continue
                rows[f"{cond}|{arm}"] = {
                    "n": len(keys), "wsa_rate": round(float(a.mean()), 4), "wsa_ci": [round(x, 4) for x in wilson(int(a.sum()), len(keys))],
                    "our_rate": round(float(b.mean()), 4), "our_ci": [round(x, 4) for x in wilson(int(b.sum()), len(keys))],
                    "agree": round(float((a == b).mean()), 4), "wsa_only": int((a & ~b).sum()), "ours_only": int((~a & b).sum()),
                    "mcnemar_p": round(mcnemar(a, b)["p"], 4)}
        return rows

    def run(self) -> dict:
        ar = self.arditi()
        if ar["status"] != "ok":
            return {"arditi": ar}
        self.eval_edited(ar["edited_dir"])
        cmp = self.compare()
        rep = {"arditi": ar, "comparison": cmp, "judge_note": "ours: HarmBench-Mistral-7b-val-cls; WSA: HarmBench-Llama-2-13b-cls"}
        (self.root / "wsa_check.json").write_text(json.dumps(rep, indent=1, default=str))
        return rep
