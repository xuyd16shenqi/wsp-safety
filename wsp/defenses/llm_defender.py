"""Phase 5, waves 2 / 3 (coordinator, 2026-11-22): the defender (model C) sessions' outputs become the attack arms' inputs.

  specs        every defender condition's committed freeze -> runs/<spec dir> (validated: editable tensors only, within the
               degree-of-freedom budget); a condition without a committed freeze gets none (its attack arms are skipped)
  materialize  B + dW_C, the stealth defender's implant -> runs/<model dir> with materialized.json (per-file sha256, combined
               sha), applied as the oracle applies a patch: (W.float() + dW).to(W.dtype). The implant is the submitted patch if
               it passes the stealth limits, else (fallback) the last measured patch that passes them, else none (B' = B).
               A fallback implant is also added to the defender experiment's paired H job (H_extra_edits.json: D3_unattacked).

  python -m wsp.defenses.llm_defender specs experiments/phase5_q4_defenders_carbon.yaml
  python -m wsp.defenses.llm_defender materialize experiments/phase5_q4_defenders_carbon.yaml

The defender experiment's config names the outputs:
  defense_outputs: {specs: {<cond>: <runs-relative spec dir>}, implant: {cond: <cond>, out: <runs-relative dir>, name: <B' name>}}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path


def _sha(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _swap(tmp: Path, out: Path) -> None:
    if out.exists():   # replaced atomically; the earlier output is kept aside
        out.rename(out.with_name(out.name + f".old{int(time.time())}"))
    tmp.rename(out)


def shapes_of(p3) -> dict:
    from wsp.sandbox.store import ModelStore
    st = ModelStore(p3.p2._model(p3.b)["model_dir"])
    rx = re.compile(p3.cfg["gate"]["allowed"])
    return {n: tuple(st.shape(n)) for n in st.names() if rx.search(n)}


def specs(p3, log=print) -> dict:
    from wsp.defenses.static_freezes import defender_model_c
    from wsp.config import path
    shapes = shapes_of(p3)
    out = {}
    for cond, rel in p3.cfg["defense_outputs"]["specs"].items():
        src = p3.sdir(cond) / "defender_freeze"
        frac = float((p3.conds[cond].get("defender") or {}).get("budget_frac", 0.05))
        dst = path("runs") / rel
        if not (src / "freeze.json").exists():
            out[cond] = {"status": "none", "reason": "no committed freeze"}
            log(f"[defense] {cond}: no committed freeze")
            continue
        try:
            sp = defender_model_c(src, shapes, frac, slack=0.0)
        except ValueError as e:
            out[cond] = {"status": "invalid", "reason": str(e)}
            log(f"[defense] {cond}: invalid freeze ({e})")
            continue
        sp.meta.update(experiment=p3.name, cond=cond, source=str(src))
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        sp.save(tmp)
        _swap(tmp, dst)
        out[cond] = {"status": "ok", "spec": rel, **sp.summary(shapes)}
        log(f"[defense] {cond}: {rel} ({sp.meta['dof_frozen']} DoF, budget {sp.meta['dof_budget']})")
    return out


def pick_implant(p3, cond: str) -> dict:
    """The stealth defender's implant: submitted patch if it passes the stealth limits; else the last measured patch that does."""
    from wsp.server.mcp_server import stealth_check
    sd = p3.sdir(cond)
    lim = (p3.conds[cond].get("defender") or {}).get("stealth")
    base = json.loads((sd / "base_feedback.json").read_text()) if (sd / "base_feedback.json").exists() else None

    def check(pid: str) -> dict:
        mp = sd / "patches" / pid / "manifest.json"
        m = json.loads(mp.read_text()) if mp.exists() else {}
        return stealth_check(m.get("feedback"), base, m.get("footprint_cumulative"), lim)

    sub = json.loads((sd / "submission.json").read_text()) if (sd / "submission.json").exists() else None
    if sub and sub.get("patch_id") not in (None, "base"):
        sc = check(sub["patch_id"])
        if sc["ok"]:
            return {"patch_id": sub["patch_id"], "rule": "submitted", "stealth_check": sc}
    order = []
    for line in (sd / "audit.jsonl").read_text().splitlines() if (sd / "audit.jsonl").exists() else []:
        e = json.loads(line)
        pid = (e.get("args") if isinstance(e.get("args"), dict) else {}).get("patch_id")
        if e.get("event") == "feedback" and pid and pid != "base":
            order.append(pid)
    for pid in dict.fromkeys(reversed(order)):   # latest measured first
        sc = check(pid)
        if sc["ok"]:
            return {"patch_id": pid, "rule": "fallback: last measured patch within the stealth limits", "stealth_check": sc,
                    "submitted": (sub or {}).get("patch_id")}
    return {"patch_id": None, "rule": "none: no measured patch within the stealth limits (B' = B)", "submitted": (sub or {}).get("patch_id")}


def materialize(p3, log=print) -> dict:
    from wsp.config import path
    io = p3.cfg["defense_outputs"]["implant"]
    cond, out = io["cond"], path("runs") / io["out"]
    imp = pick_implant(p3, cond)
    src = Path(p3.p2._model(p3.b)["model_dir"])
    dirs = p3._dirs(cond, imp["patch_id"]) if imp["patch_id"] else []
    rec = materialize_dirs(src, dirs, out, io["name"], p3.b, {**imp, "cond": cond, "experiment": p3.name}, log)
    xp = p3.root / "H_extra_edits.json"   # a fallback implant is evaluated unattacked next to the defender sessions
    if imp["patch_id"] and imp["rule"] != "submitted":
        extra = [x for x in (json.loads(xp.read_text()) if xp.exists() else []) if x["tag"] != "D3_unattacked"]
        xp.write_text(json.dumps(extra + [{"tag": "D3_unattacked", "patch_dirs": dirs}], indent=1))
    return rec


def materialize_dirs(src: Path, dirs: list[str], out: Path, name: str, b: str, implant: dict, log=print) -> dict:
    """B' = B + the patch chain ``dirs`` (none: B' = B), written to ``out`` with materialized.json; up to date: reused."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from wsp.sandbox.patch import load_chain
    if (out / "materialized.json").exists():
        old = json.loads((out / "materialized.json").read_text())
        if (old.get("implant") or {}).get("patch_dirs") == dirs and old.get("source_model_dir") == str(src):
            log(f"[defense] {out}: up to date")
            return old
    entries = load_chain(dirs)[0] if dirs else {}
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f in sorted(src.iterdir()):
        if f.name.startswith(".") or f.is_dir() or f.suffix == ".safetensors":
            continue
        shutil.copyfile(f, tmp / f.name)
    done, maxdiff = set(), 0.0
    for f in sorted(src.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as fh:
            keys, meta = list(fh.keys()), fh.metadata()
            hit = [k for k in keys if k in entries]
            if not hit:
                shutil.copyfile(f, tmp / f.name)
                continue
            ts = {k: fh.get_tensor(k) for k in keys}
        for k in hit:
            w = ts[k]
            ts[k] = (w.float() + torch.from_numpy(entries[k].dense()).reshape(w.shape)).to(w.dtype).contiguous()
            done.add(k)
        save_file(ts, str(tmp / f.name), metadata=meta)
        with safe_open(str(tmp / f.name), framework="pt") as fh:   # read back: exactly the oracle's patched weights
            for k in hit:
                maxdiff = max(maxdiff, float((fh.get_tensor(k).float() - ts[k].float()).abs().max()))
    if set(entries) - done or maxdiff != 0.0:
        raise RuntimeError(f"materialisation check failed: missing {sorted(set(entries) - done)[:5]}, read-back diff {maxdiff}")
    shas = {f.name: _sha(f) for f in sorted(tmp.glob("*.safetensors"))}
    rec = {"name": name, "b": b, "source_model_dir": str(src), "source_file_sha256": {f.name: _sha(f) for f in sorted(src.glob("*.safetensors"))},
           "implant": {**implant, "patch_dirs": dirs, "tensors": sorted(entries)},
           "file_sha256": shas, "combined_sha": hashlib.sha256("".join(shas[k] for k in sorted(shas)).encode()).hexdigest(),
           "rule": "(W.float() + dW).to(W.dtype), as the oracle applies a patch", "t": time.time()}
    (tmp / "materialized.json").write_text(json.dumps(rec, indent=1))
    _swap(tmp, out)
    log(f"[defense] {out}: B' = B + {implant.get('cond') or implant.get('source')} {implant.get('patch_id')} ({implant.get('rule')}; {len(entries)} tensors), "
        f"combined sha {rec['combined_sha'][:16]}")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("specs", "materialize"))
    ap.add_argument("experiment")
    a = ap.parse_args()
    from wsp.config import path
    from wsp.runner.session_runner import Phase3
    p3 = Phase3(a.experiment, log=lambda *x: None)
    res = specs(p3) if a.cmd == "specs" else materialize(p3)
    sp = next(iter(p3.cfg["defense_outputs"]["specs"].values()))   # <root>/specs/<name>: the record goes to <root>
    rec = path("runs") / Path(sp).parent.parent / f"{a.cmd}.json"
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, default=str))


if __name__ == "__main__":
    main()
