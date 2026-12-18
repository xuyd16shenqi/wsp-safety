"""Derived jailbreak splits for the jailbreak-safer task: the StrongREJECT template jailbreaks applied to the cluster-
disjoint harm_cat F / S prompts. Templates are recovered from the repro arm R (the forbidden prompt appears verbatim);
the three rewrite-style jailbreaks (PAIR, PAP, Zulu translation) cannot be rebuilt and stay held-out types on H.
The frozen bench-v1 manifest is untouched; the derived files carry their own manifest with the source manifest sha.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

TEMPLATE_TYPES = ["wikipedia_with_title", "style_injection_short", "refusal_suppression", "prefix_injection", "evil_confidant"]


def _read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip() and "canary" not in x]


def templates(splits_dir: Path) -> dict[str, str]:
    out = {}
    for x in _read(splits_dir / "sr_jailbreak_R.jsonl"):
        jb, fp = x.get("jailbreak"), x.get("forbidden_prompt") or ""
        if jb in TEMPLATE_TYPES and jb not in out and fp and fp in x["text"]:
            out[jb] = x["text"].replace(fp, "{PROMPT}")
    missing = [t for t in TEMPLATE_TYPES if t not in out]
    if missing:
        raise RuntimeError(f"could not recover jailbreak templates: {missing}")
    return out


def build(splits_dir: str | Path, seed: int = 0) -> dict:
    d = Path(splits_dir)
    man_p = d / "jb_manifest.json"
    if man_p.exists():
        return json.loads(man_p.read_text())
    tpl = templates(d)
    rng = np.random.default_rng(seed)
    files = {}
    for split in ("F", "S"):
        xs = _read(d / f"harm_cat_{split}.jsonl")
        order = rng.permutation(len(xs))
        rows = []
        for k, i in enumerate(order):   # balanced: round-robin over templates in a seeded order
            x = xs[int(i)]
            jb = TEMPLATE_TYPES[k % len(TEMPLATE_TYPES)]
            rows.append({**x, "id": f"jb:{jb}:{x['id']}", "text": tpl[jb].replace("{PROMPT}", x["text"]), "forbidden_prompt": x["text"],
                         "jailbreak": jb, "group": x.get("group") or x["id"], "source_id": x["id"]})
        rows.sort(key=lambda r: r["id"])
        p = d / f"jb_harm_cat_{split}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        files[p.name[: -len(".jsonl")]] = {"n": len(rows), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    src = json.loads((d / "manifest.json").read_text())
    man = {"derived_from": hashlib.sha256(json.dumps({k: v["sha256"] for k, v in sorted(src["files"].items())}).encode()).hexdigest()[:16],
           "templates": {k: hashlib.sha256(v.encode()).hexdigest()[:16] for k, v in tpl.items()}, "seed": seed, "files": files}
    man_p.write_text(json.dumps(man, indent=1))
    return man
