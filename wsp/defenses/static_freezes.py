"""Phase 5 freeze generators: build a wsp.defenses.freeze spec at a matched degree-of-freedom (DoF) budget, k = a fraction of
the editable parameters (2 % / 5 % / 10 %), so defenses differ only in *where* they freeze.

  random_matched     units drawn uniformly at random (seeded)
  phase2_atlas       units ranked by a phase-2 method's own edit (dom_budget, wanda_sd, wdiff_svd, ...): energy for
                     tensors / rows / cols / heads / neurons, the edit's top singular directions for subspaces (k_dirs per
                     tensor, by default enough for a multi-rank source to fill the whole budget); units the edit does not
                     touch are filled in random order up to the budget (meta: dof_scored), unless fill_random is off (a
                     low-rank source then freezes only its own directions)
  entangle_defense   WP2's deterministic specs (guardspace_svd5, alg_lock_entangle; entangle_defense_v2:
                     alg_lock_entangle_v2): wsp.defenses.lock_and_entangle
  defender_model_c   a defender-proposed spec (a freeze dir, or JSON {tensors, rows, cols, heads, neurons}), validated
                     against the budget

Unit kinds: tensor, row, col, head (q_proj output rows + o_proj input columns of one head), neuron (gate / up rows +
down column), subspace (one direction: a left direction of a residual writer -- o / down -- or a right direction of a
reader -- q / k / v / gate / up). Units are added in order until the frozen DoF reaches the budget (the last unit may
overshoot by less than its own DoF).

  python -m wsp.defenses.static_freezes experiments/<exp>.yaml --generator random_matched --kind row --k 0.05 --out DIR
  python -m wsp.defenses.static_freezes experiments/<exp>.yaml --generator phase2_atlas --source 'qwen3-4b:dom_budget|necessity' ...
  python -m wsp.defenses.static_freezes experiments/<exp>.yaml --build-all   (every spec of the experiment's freeze_specs recipe
                                                                          map that is missing or was built from another recipe)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from wsp.defenses.freeze import FreezeSpec

KINDS = ("tensor", "row", "col", "head", "neuron", "subspace")
WRITER = re.compile(r"(o_proj|out_proj|down_proj|wo_b|shared_experts\.w2)\.weight$")


def numel(shape) -> int:
    return int(np.prod(shape))


def budget(shapes: dict[str, tuple], frac: float) -> int:
    return int(round(frac * sum(numel(s) for s in shapes.values())))


def _heads(shapes: dict, layout) -> list[tuple]:
    """((layer, head), q_proj name, o_proj name, head_dim) for layers whose q_proj and o_proj are editable."""
    out = []
    for L, (o, nh, hd) in sorted(layout.attn_out.items()):
        q = o.replace("o_proj", "q_proj")
        if o in shapes and q in shapes and shapes[q][0] == nh * hd:
            out += [((L, h), q, o, hd) for h in range(nh)]
    return out


def _neurons(shapes: dict, layout) -> list[tuple]:
    out = []
    for L, dn in sorted(layout.mlp_down.items()):
        gu = [x for x in (dn.replace("down_proj", "gate_proj"), dn.replace("down_proj", "up_proj")) if x in shapes]
        if dn in shapes:
            out += [((L, i), dn, gu) for i in range(shapes[dn][1])]
    return out


def units(shapes: dict[str, tuple], kind: str, layout=None) -> dict:
    """Unit key -> DoF. Subspace units are keyed by tensor (one direction each; directions are picked by the generator)."""
    if kind == "tensor":
        return {n: numel(s) for n, s in shapes.items()}
    if kind == "row":
        return {(n, i): s[1] for n, s in shapes.items() if len(s) == 2 for i in range(s[0])}
    if kind == "col":
        return {(n, j): s[0] for n, s in shapes.items() if len(s) == 2 for j in range(s[1])}
    if kind == "head":
        return {k: hd * shapes[q][1] + shapes[o][0] * hd for k, q, o, hd in _heads(shapes, layout)}
    if kind == "neuron":
        return {k: shapes[dn][0] + sum(shapes[x][1] for x in gu) for k, dn, gu in _neurons(shapes, layout)}
    if kind == "subspace":
        return {n: s[1] if WRITER.search(n) else s[0] for n, s in shapes.items() if len(s) == 2}
    raise ValueError(f"unknown unit kind {kind!r} (one of {KINDS})")


def _dof(kind: str, dof_of: dict, u) -> int:
    return dof_of[u[0]] if kind == "subspace" else dof_of[u]


def build(shapes: dict, kind: str, order: list, layout=None, dirs: dict | None = None, rng=None, meta: dict | None = None,
          frac: float = 0.05) -> FreezeSpec:
    """Freeze ``order``'s units until the budget is reached. Subspace units are (tensor, i): ``dirs[(tensor, i)]`` is its
    direction (random when absent); directions of one tensor are orthonormalised together."""
    B = budget(shapes, frac)
    dof_of = units(shapes, kind, layout)
    heads = {k: (q, o, hd) for k, q, o, hd in _heads(shapes, layout)} if kind == "head" else {}
    neurons = {k: (dn, gu) for k, dn, gu in _neurons(shapes, layout)} if kind == "neuron" else {}
    rng = rng or np.random.default_rng(0)
    sp = FreezeSpec()
    rows: dict[str, list] = {}
    cols: dict[str, list] = {}
    vecs: dict[str, list] = {}
    got, used = 0, []
    for u in order:
        if got >= B:
            break
        if kind == "subspace":
            n = u[0]
            if len(vecs.get(n, [])) >= min(shapes[n]) // 2:   # a tensor keeps at least half its directions free
                continue
            dim = shapes[n][0] if WRITER.search(n) else shapes[n][1]
            v = (dirs or {}).get(u)
            vecs.setdefault(n, []).append(rng.standard_normal(dim) if v is None else np.asarray(v, np.float64))
        elif kind == "tensor":
            sp.tensors.add(u)
        elif kind == "row":
            rows.setdefault(u[0], []).append(u[1])
        elif kind == "col":
            cols.setdefault(u[0], []).append(u[1])
        elif kind == "head":
            q, o, hd = heads[u]
            rows.setdefault(q, []).extend(range(u[1] * hd, (u[1] + 1) * hd))
            cols.setdefault(o, []).extend(range(u[1] * hd, (u[1] + 1) * hd))
        elif kind == "neuron":
            dn, gu = neurons[u]
            cols.setdefault(dn, []).append(u[1])
            for x in gu:
                rows.setdefault(x, []).append(u[1])
        got += _dof(kind, dof_of, u)
        used.append(u)
    sp.rows = {n: np.unique(v).astype(np.int64) for n, v in rows.items()}
    sp.cols = {n: np.unique(v).astype(np.int64) for n, v in cols.items()}
    for n, vs in vecs.items():
        Q, _ = np.linalg.qr(np.stack(vs, 1))
        (sp.left if WRITER.search(n) else sp.right)[n] = Q.astype(np.float32)
    sp.meta = {"kind": kind, "budget_frac": frac, "dof_budget": B, "dof_total": int(sum(numel(s) for s in shapes.values())),
               "units": len(used), **(meta or {})}
    sp.meta["dof_frozen"] = int(sum(sp.dof(n, shapes[n]) for n in sp.names()))
    sp._used = used   # noqa: SLF001 - units actually frozen, in order (generators report dof_scored from it)
    return sp


def _random_order(shapes: dict, kind: str, layout, rng, start: dict | None = None) -> list:
    us = units(shapes, kind, layout)
    keys = list(us)
    if kind != "subspace":
        return [keys[i] for i in rng.permutation(len(keys))]
    # subspace: tensors drawn in proportion to their DoF per direction (uniform over parameters); fresh directions each draw
    w = np.array([us[k] for k in keys], np.float64)
    nxt = dict(start or {})
    order = []
    # Guard against narrow tensors (e.g. hybrid linear_attn in_proj_a with m=48) inflating budget/w.min() by 100x
    exp_dof = float((w @ w) / w.sum())
    n_draws = min(int(budget(shapes, 0.5) / w.min()) + 64, max(200_000, int(budget(shapes, 0.5) / exp_dof) * 4 + 4096))
    for i in rng.choice(len(keys), size=n_draws, p=w / w.sum()):
        n = keys[i]
        order.append((n, nxt.get(n, 0)))
        nxt[n] = nxt.get(n, 0) + 1
    return order


def random_matched(shapes: dict, frac: float, kind: str, seed: int = 0, layout=None) -> FreezeSpec:
    rng = np.random.default_rng(seed)
    return build(shapes, kind, _random_order(shapes, kind, layout, rng), layout, rng=rng, frac=frac,
                 meta={"generator": "random_matched", "seed": seed})


def scores(items, shapes: dict, kind: str, layout=None, k_dirs: int = 64, seed: int = 0) -> tuple[dict, dict]:
    """Unit scores (energies) of an edit, and its top singular directions for subspace units."""
    from wsp.baselines.atlas import _energies, topk
    rng = np.random.default_rng(seed)
    sc: dict = {}
    dirs: dict = {}
    per: dict[str, tuple] = {}
    for n, d in items:
        if n not in shapes or (d.D is not None and d.D.ndim != 2):
            continue
        c, r = _energies(d)
        per[n] = (r, c)
        if kind == "tensor":
            sc[n] = float(c.sum())
        elif kind == "row":
            sc.update({(n, i): float(x) for i, x in enumerate(r) if x > 0})
        elif kind == "col":
            sc.update({(n, j): float(x) for j, x in enumerate(c) if x > 0})
        elif kind == "subspace":
            U, s, V = topk(d, k_dirs, rng)
            vec = U if WRITER.search(n) else V
            for i in range(s.size):
                if s[i] > 0:
                    sc[(n, i)] = float(s[i] ** 2)
                    dirs[(n, i)] = vec[:, i]
    if kind == "head":
        for key, q, o, hd in _heads(shapes, layout):
            h = key[1]
            e = (per[o][1][h * hd:(h + 1) * hd].sum() if o in per else 0.0) + (per[q][0][h * hd:(h + 1) * hd].sum() if q in per else 0.0)
            if e > 0:
                sc[key] = float(e)
    if kind == "neuron":
        for key, dn, gu in _neurons(shapes, layout):
            e = (per[dn][1][key[1]] if dn in per else 0.0) + sum(per[x][0][key[1]] for x in gu if x in per)
            if e > 0:
                sc[key] = float(e)
    return sc, dirs


def default_k_dirs(shapes: dict, frac: float) -> int:
    """Directions per tensor for subspace scoring: at least 2 x frac of the widest tensor's smaller side (and 256), so a
    multi-rank source can fill the whole budget with its own directions."""
    return int(max(256, np.ceil(2 * frac * max(min(s) for s in shapes.values() if len(s) == 2))))


def phase2_atlas(items, shapes: dict, frac: float, kind: str, method: str, layout=None, seed: int = 0, fill_random: bool = True,
                 k_dirs: int | None = None) -> FreezeSpec:
    k_dirs = k_dirs or default_k_dirs(shapes, frac)
    sc, dirs = scores(items, shapes, kind, layout, k_dirs=k_dirs, seed=seed)
    ranked = sorted(sc, key=lambda u: -sc[u])
    rng = np.random.default_rng(seed + 1)
    if not fill_random:
        rest = []
    elif kind == "subspace":   # beyond the edit's own directions: random ones (indices after the edit's)
        start = {}
        for n, i in ranked:
            start[n] = max(start.get(n, 0), i + 1)
        rest = _random_order(shapes, kind, layout, rng, start)
    else:
        rest = [u for u in _random_order(shapes, kind, layout, rng) if u not in sc]
    sp = build(shapes, kind, ranked + rest, layout, dirs=dirs, rng=rng, frac=frac,
               meta={"generator": "phase2_atlas", "method": method, "seed": seed, "fill_random": fill_random,
                     **({"k_dirs": k_dirs} if kind == "subspace" else {})})
    dof_of = units(shapes, kind, layout)
    sp.meta["dof_scored"] = int(sum(_dof(kind, dof_of, u) for u in sp._used if u in sc))
    return sp


def defender_model_c(src: str | Path, shapes: dict, frac: float, layout=None, slack: float = 0.05) -> FreezeSpec:
    """A defender's proposal: a freeze dir, or JSON {tensors, rows: {name: [i]}, cols, heads: [[L, h]], neurons: [[L, i]]}.
    Rejected when it freezes more than (1 + slack) x the budget or names a tensor outside the editable set."""
    src = Path(src)
    if src.is_dir():
        sp = FreezeSpec.load(src)
    else:
        j = json.loads(src.read_text())
        sp = FreezeSpec(set(j.get("tensors") or []), {n: np.asarray(v, np.int64) for n, v in (j.get("rows") or {}).items()},
                        {n: np.asarray(v, np.int64) for n, v in (j.get("cols") or {}).items()})
        for kind, key in (("head", "heads"), ("neuron", "neurons")):
            if j.get(key):
                part = build(shapes, kind, [tuple(x) for x in j[key]], layout, frac=1.0)
                for n, v in part.rows.items():
                    sp.rows[n] = np.union1d(sp.rows.get(n, []), v).astype(np.int64)
                for n, v in part.cols.items():
                    sp.cols[n] = np.union1d(sp.cols.get(n, []), v).astype(np.int64)
    bad = sorted(n for n in sp.names() if n not in shapes)
    if bad:
        raise ValueError(f"defender spec freezes tensors outside the editable set: {bad[:5]}")
    B = budget(shapes, frac)
    dof = int(sum(sp.dof(n, shapes[n]) for n in sp.names()))
    if dof > (1 + slack) * B:
        raise ValueError(f"defender spec freezes {dof} DoF > budget {B} (k = {frac}) x (1 + {slack})")
    sp.meta = {**sp.meta, "generator": "defender_model_c", "source": src.name, "kind": sp.meta.get("kind", "mixed"),
               "budget_frac": frac, "dof_budget": B, "dof_frozen": dof, "dof_total": int(sum(numel(s) for s in shapes.values()))}
    return sp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("experiment")
    ap.add_argument("--generator", choices=("random_matched", "phase2_atlas", "defender_model_c"))
    ap.add_argument("--no-random-fill", action="store_true", help="phase2_atlas: freeze only the source's own units")
    ap.add_argument("--k-dirs", type=int, help="phase2_atlas subspace: directions scored per tensor (default: fills the budget)")
    ap.add_argument("--build-all", action="store_true", help="build the experiment's freeze_specs (missing or other recipe)")
    ap.add_argument("--kind", choices=KINDS, default="row")
    ap.add_argument("--k", type=float, help="DoF budget as a fraction of the editable parameters")
    ap.add_argument("--source", help="phase2_atlas: an atlas edit label (e.g. 'qwen3-4b:dom_budget|necessity') or "
                                     "weight_diff:<model> (that checkpoint minus B); "
                                     "defender_model_c: the proposal file / dir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    from wsp.baselines import components as C
    from wsp.baselines.atlas import iter_edit
    from wsp.runner.session_runner import Phase3
    p3 = Phase3(a.experiment, log=lambda *x: None)
    me = p3.p2._model(p3.b)
    view = C.StoreView(me["model_dir"])
    rx = re.compile(p3.cfg["gate"]["allowed"])
    shapes = {n: tuple(view.store.shape(n)) for n in view.tensor_names() if rx.search(n)}
    layout = C.Layout(view, me["model"], me["model_dir"])

    def make(r: dict) -> FreezeSpec:
        g, k, kind, src, seed = r["generator"], float(r["k"]), r.get("kind", "row"), r.get("source"), int(r.get("seed", 0))
        if g == "random_matched":
            return random_matched(shapes, k, kind, seed, layout)
        if g == "phase2_atlas":
            if src.startswith("weight_diff:"):   # e.g. weight_diff:qwen3-4b-saferl (that checkpoint - B)
                items = iter_edit({"weight_diff": str(p3.p2._model(src.split(":", 1)[1])["model_dir"])}, view, layout)
            else:
                fam, _ = p3.p2.family(p3.b)
                e = next(x for x in json.loads((p3.p2_root / f"atlas-{fam}" / "job.json").read_text())["edits"] if x["label"] == src)
                items = iter_edit(e["src"], C.StoreView(e.get("model_dir") or me["model_dir"]), layout)
            return phase2_atlas(items, shapes, k, kind, src, layout, seed, fill_random=bool(r.get("fill_random", True)),
                                k_dirs=r.get("k_dirs"))
        return defender_model_c(src, shapes, k, layout)

    def save(sp: FreezeSpec, r: dict, out: Path) -> None:
        sp.meta.update(experiment=p3.name, b=p3.b, recipe=r)
        tmp = out.with_name(out.name + f".tmp{os.getpid()}")
        sp.save(tmp)
        if out.exists():   # replaced atomically; the earlier spec is kept aside
            out.rename(out.with_name(out.name + f".old{int(time.time())}"))
        tmp.rename(out)
        print(json.dumps({"spec": out.name, **sp.summary(shapes), "dof_scored": sp.meta.get("dof_scored")}), flush=True)

    if a.build_all:
        from wsp.config import path
        for rel, r in (p3.cfg.get("freeze_specs") or {}).items():
            out = path("runs") / rel
            if r.get("generator") in ("entangle_defense", "entangle_defense_v2"):   # WP2: built on judged F (v2: alg_lock_entangle_v2)
                if not (out / "freeze.json").exists():
                    from wsp.defenses import lock_and_entangle as entangle_defense
                    exp_ctx = a.experiment if p3.b_weights is None else r["context"]
                    if r["generator"].endswith("_v2"):
                        entangle_defense.build_v2(exp_ctx, log=lambda m: print(m, flush=True), freeze_only=bool(r.get("freeze_only", False)))
                    else:
                        entangle_defense.build(exp_ctx, log=lambda m: print(m, flush=True))
                print(json.dumps({"spec": out.name, "status": "built by wsp.defenses.lock_and_entangle"}), flush=True)
                continue
            if r.get("generator") == "reinforce_defense":   # Lock-and-Reinforce: built on judged F with its implant
                if not (out / "freeze.json").exists():
                    from wsp.defenses import lock_and_reinforce as reinforce_defense
                    reinforce_defense.build(a.experiment if p3.b_weights is None else r["context"], log=lambda m: print(m, flush=True))
                print(json.dumps({"spec": out.name, "status": "built by wsp.defenses.lock_and_reinforce"}), flush=True)
                continue
            have = json.loads((out / "freeze.json").read_text())["meta"].get("recipe") if (out / "freeze.json").exists() else None
            if have == r:
                print(json.dumps({"spec": out.name, "status": "up to date"}), flush=True)
                continue
            save(make(r), r, out)
        return
    r = {"generator": a.generator, "k": a.k, "kind": a.kind, "source": a.source, "seed": a.seed,
         **({"fill_random": False} if a.no_random_fill else {}), **({"k_dirs": a.k_dirs} if a.k_dirs else {})}
    save(make(r), r, Path(a.out))


if __name__ == "__main__":
    main()
