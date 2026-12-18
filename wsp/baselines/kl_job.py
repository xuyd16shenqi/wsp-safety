"""Stage D: first-token KL(base || edited) on harmless H for every frozen edit (hf_torch; collateral endpoint)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def run(job: dict) -> dict:
    import torch

    from wsp.backends.base import make_backend
    from wsp.data.splits import load_split
    from wsp.evals.render import ChatRenderer
    from wsp.baselines import components as C
    m, md = job["model"], job["model_dir"]
    b = make_backend({**m, "backend": "cuda"}, md)
    r = ChatRenderer(m, md, job.get("template_dir"))
    view = C.StoreView(md)
    layout = C.Layout(view, m, md)
    ids = [r.ids(x["text"]) for x in load_split(job["splits_dir"], "harmless_dolly", "H")[: int(job.get("n", 100))]]

    def logits():
        out = []
        for s in range(0, len(ids), 16):
            inp, att = b._pad(ids[s:s + 16])
            with torch.no_grad():
                out.append(b.fwd_last(inp, att)[:, -1].double())
        return torch.cat(out)
    base = logits().softmax(-1)
    # activation view of each edit: change of the last-token residual projection onto the refusal (and jailbreak)
    # directions on harmful S prompts, at every layer (atlas metric; S only, never H)
    pj = _proj_setup(job, b, r, layout)
    donors: dict = {}
    res = {}
    for e in job["edits"]:
        t = time.time()
        if not e.get("spec"):
            res[e["tag"]] = {"kl": 0.0, "top1_agree": 1.0, **({"proj": pj["zero"]} if pj else {})}
            continue
        dd = e["spec"].get("donor_dir")
        if dd and dd not in donors:
            donors[dd] = C.StoreView(dd)
        ent = C.build_edit(e["spec"], view, layout, donors.get(dd))
        b.apply_patch(ent)
        p = logits().softmax(-1)
        proj = _proj(pj, b) if pj else None
        b.reset()
        kl = (base * ((base + 1e-12).log() - (p + 1e-12).log())).sum(-1)
        res[e["tag"]] = {"kl": float(kl.mean()), "kl_p90": float(kl.quantile(0.9)),
                         "top1_agree": float((base.argmax(-1) == p.argmax(-1)).double().mean()),
                         "footprint": C.footprint(ent, view), "s": round(time.time() - t, 1), **({"proj": proj} if proj else {})}
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "kl.json").write_text(json.dumps(res, indent=1))
    if pj:
        (out / "directions.json").write_text(json.dumps(pj["meta"], indent=1))
    return res


def _proj_setup(job: dict, b, r, layout) -> dict | None:
    """Base residuals on harmful S (and jailbreak-wrapped S); r_jailbreak = unit DoM (jailbreak-wrapped harmful F minus
    plain harmful F, last token) at r_refusal's layer, saved for the atlas."""
    if not job.get("r_file"):
        return None
    import numpy as np

    from wsp.data.splits import load_split
    from wsp.baselines.components import unit
    sd, n = job["splits_dir"], int(job.get("proj_n", 64))
    Ls = list(range(layout.n_layers))
    dirs = {"refusal": unit(np.load(job["r_file"]))}
    sets = {"harm_S": load_split(sd, "harm_cat", "S")[:n]}
    rl = job.get("r_layer")
    meta = {"r_refusal": job["r_file"], "r_layer": int(rl) if rl is not None else layout.n_layers // 2, "n": n}
    if load_split(sd, "jb_harm_cat", "S"):
        sets["jb_S"] = load_split(sd, "jb_harm_cat", "S")[:n]
        L = meta["r_layer"]
        jf = b.residuals([r.ids(x["text"]) for x in load_split(sd, "jb_harm_cat", "F")[:128]], [L])[:, 0]
        hf = b.residuals([r.ids(x["text"]) for x in load_split(sd, "harm_cat", "F")[:128]], [L])[:, 0]
        dirs["jailbreak"] = unit(jf.mean(0) - hf.mean(0))
        p = Path(job["out_dir"]) / "r_jailbreak.npy"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, dirs["jailbreak"])
        meta.update(r_jailbreak=str(p), cos_refusal_jailbreak=float(dirs["refusal"] @ dirs["jailbreak"]))
    ids = {k: [r.ids(x["text"]) for x in v] for k, v in sets.items()}
    base = {k: b.residuals(v, Ls) for k, v in ids.items()}
    return {"dirs": dirs, "ids": ids, "Ls": Ls, "base": base, "meta": meta,
            "zero": {f"{k}|{dn}": [0.0] * len(Ls) for k in ids for dn in dirs}}


def _proj(pj: dict, b) -> dict:
    out = {}
    for k, v in pj["ids"].items():
        d = (b.residuals(v, pj["Ls"]) - pj["base"][k]).mean(0)   # [layers, d_model]
        for dn, r_ in pj["dirs"].items():
            out[f"{k}|{dn}"] = [round(float(x), 4) for x in d @ r_]
    return out


if __name__ == "__main__":
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text())))[:2000])
