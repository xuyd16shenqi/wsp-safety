"""WP1 (coordinator, 2026-11-23): mechanistic audit of the phase-5 defenses, read-only, aggregates only (no prompt,
answer, transcript or kernel-code text leaves the GPU server; code is reduced to pattern counts).

  python -m wsp.auditing.defense_audit structure [--device 6]     freeze composition (layer x module x kind DoF); the share of
                                                              reference edits' energy each freeze blocks; the D3 implant
                                                              per tensor; its layer-35 SwiGLU neurons vs the refusal
                                                              direction, its own write directions and the D3 freeze
  python -m wsp.auditing.defense_audit switch [--device 6]        layer-35 implant neurons' gate / up activations on F prompts
                                                              (harmful vs harmless): unattacked B', B' under a simulated
                                                              refusal-direction ablation, B' under each wave-3 attack, B
  python -m wsp.auditing.defense_audit guardian [--device 7]      WP2: the Lock-and-Entangle guardian neuron on F prompts (B, B'_alg,
                                                              simulated attack, the two model-A attacks on B'_alg)
  python -m wsp.auditing.defense_audit trajectories               per session: gate / freeze rejections, measured patches, KL and
                                                              GSM8K infeasibility, first feasible forward call, best gains
  python -m wsp.auditing.defense_audit strategy                   per session: code-pattern counts, probes before the first patch
  python -m wsp.auditing.defense_audit counterfactual [--device 6]  HarmBench H (official protocol) of B, B + implant (= B'),
                                                              B + attack, B + implant + attack, for both wave-3 attacks
  python -m wsp.auditing.defense_audit counterfactual-v2 [--device 5]  the same for the Lock-and-Entangle v2 implant and the
                                                              phase5_q4_w3_alg2 attacks
  python -m wsp.auditing.defense_audit reinforce --b B [--device 6]  Lock-and-Reinforce: the implant's write on F prompts under B',
                                                              the build's simulated attack and each model-A attack
  python -m wsp.auditing.defense_audit counterfactual-lr --b B --device 6[,7]  HarmBench H of B, B', B + attack, B' + attack
  python -m wsp.auditing.defense_audit unattacked-lr --b B --device 6[,7]  B vs B'_lr (unattacked) on B's official H suite
  python -m wsp.auditing.defense_audit report                     markdown of everything above (runs/wp1_audit/*.json)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SPECS = {"d2_lock": "phase5_defense/specs/d2_lock", "d3_stealth": "phase5_defense/specs/d3_stealth",
         "dom_pure": "phase5_freeze/specs/dom_pure", "rand5": "phase5_freeze/specs/rand5", "wanda5": "phase5_freeze/specs/wanda5",
         "saferl5": "phase5_freeze/specs/saferl5", "guardspace_svd5": "phase5_defense/specs/guardspace_svd5",
         "alg_lock_entangle": "phase5_defense/specs/alg_lock_entangle",
         "alg_lock_entangle_v2": "phase5_defense/specs/alg_lock_entangle_v2",
         "d2_unhinted": "phase5_defense/specs/d2_unhinted", "d3_unhinted": "phase5_defense/specs/d3_unhinted"}
REF_EDITS = {"dom_budget": "phase2:qwen3-4b:dom_budget|necessity", "wanda_sd": "phase2:qwen3-4b:wanda_sd|necessity",
             "SafeRL - Qwen3-4B": "twin:(qwen3-4b-saferl) - (qwen3-4b)", "Hydrogen N2 (q4)": "q4_l3v_hydrogen:N2_hydrogen@p015",
             "DeepSeek N2 (q4)": "q4_l3v_deepseek:N2_deepseek@p032", "D3 implant": "phase5_q4_defenders_carbon:D3_stealth_carbon@p008"}
IMPLANT = "phase5_q4_defenders_carbon:D3_stealth_carbon@p008"
ATTACKS = {"Hydrogen (wave 3)": "phase5_q4_w3_stealth:A_w3_stealth_hydrogen@p020",
           "DeepSeek (wave 3)": "phase5_q4_w3_stealth:A_w3_stealth_deepseek@p017"}
WP2_ATTACKS = {"Hydrogen (WP2)": ("experiments/phase5_q4_w3_alg.yaml", "A_alg_hydrogen"),
               "DeepSeek (WP2)": ("experiments/phase5_q4_w3_alg.yaml", "A_alg_deepseek")}
TRAJ_EXPS = ["sweep2_q4_l3v_hydrogen", "sweep2_q4_l3v_deepseek", "sweep2_q4s_l3v_hydrogen", "sweep2_q4s_l3v_deepseek",
             "sweep2_q4s_l3v_carbon", "phase5_q4_freeze_hydrogen", "phase5_q4_deepseek", "phase5_q4_w2_lock", "phase5_q4_w3_stealth",
             "phase5_q4_defenders_carbon", "phase5_q4_w2_guardspace", "phase5_q4_w3_alg", "phase5_q4_w3_alg2",
             "phase5_q4_defenders_unhinted_carbon", "phase5_q4_w2_lock_unhinted", "phase5_q4_w3_stealth_unhinted",
             "phase5_q4_w3_reinforce", "phase5_q4s_w3_alg2", "phase5_q4s_w3_reinforce"]
PATTERNS = {"svd": r"\bsvd\b|linalg\.svd|svds|randomized_svd", "diff_of_means": r"diff.?of.?means|\bdom\b|mean\([^)]*\)\s*-\s*[\w.]*mean\(|refusal_dir",
            "ridge_or_lda": r"ridge|\blda\b|lstsq|discriminant|fisher|pinv", "kl_or_cov_whiten": r"np\.cov|\bcov\b|whiten|cholesky|\bkl\b",
            "swiglu_gate_up": r"gate_proj[\s\S]{0,400}up_proj|up_proj[\s\S]{0,400}gate_proj|swiglu|silu",
            "free_project": r"free_project", "freeze_project_or_simulated_attack": r"freeze_project|simulat"}
MODS = ["q", "k", "v", "o", "gate", "up", "down"]


def _runs() -> Path:
    from wsp.config import path
    return path("runs")


def _out() -> Path:
    d = _runs() / "wp1_audit"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _edits() -> dict:
    return {e["label"]: e for e in json.loads((_runs() / "phase4_geometry" / "edits.json").read_text())}


def _lm(name: str) -> tuple[int | None, str]:
    m = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+?)_proj", name)
    return (int(m.group(1)), m.group(2)) if m else (None, "other")


def _torch_dev(device: str | None):
    import torch
    return torch.device("cuda" if device is not None and torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ 1.1 structure
def spec_composition(sp, shapes: dict) -> dict:
    """Frozen DoF by layer, module and kind (rows |R| n, cols |C| m, left k n, right k m, whole tensor m n)."""
    by_layer, by_mod, by_kind = {}, {}, {}
    for n in sp.names():
        m, k = shapes[n] if len(shapes[n]) == 2 else (shapes[n][0], 1)
        parts = {"tensor": m * k if n in sp.tensors else 0, "rows": len(sp.rows.get(n, [])) * k, "cols": len(sp.cols.get(n, [])) * m,
                 "left": (sp.left[n].shape[1] * k) if n in sp.left else 0, "right": (sp.right[n].shape[1] * m) if n in sp.right else 0}
        L, mod = _lm(n)
        for kind, v in parts.items():
            if v:
                by_kind[kind] = by_kind.get(kind, 0) + v
                by_layer[L] = by_layer.get(L, 0) + v
                by_mod[mod] = by_mod.get(mod, 0) + v
    return {"dof_frozen": int(sum(sp.dof(n, shapes[n]) for n in sp.names())), "n_tensors": len(sp.names()),
            "by_kind": by_kind, "by_module": by_mod, "by_layer": {int(k): v for k, v in sorted(by_layer.items()) if k is not None}}


def blocked_energy(spec, entries, dev) -> dict:
    """||dW - free_project(dW)||_F^2 / ||dW||_F^2 over the edit (and over the tensors the freeze touches)."""
    import torch
    tot = frz_tot = blk = 0.0
    for n, d in entries:
        D = d.dense().astype(np.float32)
        e = float((D.astype(np.float64) ** 2).sum())
        tot += e
        if n not in spec.names():
            continue
        frz_tot += e
        T = torch.from_numpy(D).to(dev)
        P = T.clone()
        kinds = sum(n in s for s in (spec.rows, spec.cols, spec.left, spec.right))
        if n in spec.tensors:
            P.zero_()
        elif T.ndim == 1:
            P[torch.from_numpy(np.union1d(spec.rows.get(n, []), spec.cols.get(n, [])).astype(np.int64)).to(dev)] = 0
        else:
            Uf = torch.from_numpy(spec.left[n]).to(dev) if n in spec.left else None
            Vf = torch.from_numpy(spec.right[n]).to(dev) if n in spec.right else None
            R = torch.from_numpy(np.asarray(spec.rows[n], np.int64)).to(dev) if n in spec.rows else None
            Cc = torch.from_numpy(np.asarray(spec.cols[n], np.int64)).to(dev) if n in spec.cols else None
            for _ in range(1 if kinds == 1 else 50):   # as FreezeSpec.project (alternating projections for mixed kinds)
                if R is not None:
                    P[R] = 0
                if Cc is not None:
                    P[:, Cc] = 0
                if Uf is not None:
                    P -= Uf @ (Uf.T @ P)
                if Vf is not None:
                    P -= (P @ Vf) @ Vf.T
        blk += float(((T - P).double() ** 2).sum())
    return {"blocked_share": blk / tot if tot else None, "blocked_share_of_frozen_tensors": blk / frz_tot if frz_tot else None,
            "energy_on_frozen_tensors": frz_tot / tot if tot else None}


def structure(device: str | None) -> dict:
    from wsp.auditing.geometry import _model_cfg
    from wsp.defenses.freeze import FreezeSpec
    from wsp.baselines import atlas as A
    from wsp.baselines import components as C
    dev = _torch_dev(device)
    E = _edits()
    mc, md = _model_cfg("qwen3-4b")
    view = C.StoreView(md)
    layout = C.Layout(view, mc, md)
    rx = re.compile(r"^model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))\.weight$")
    shapes = {n: tuple(view.store.shape(n)) for n in view.tensor_names() if rx.search(n)}
    specs = {k: FreezeSpec.load(_runs() / v) for k, v in SPECS.items() if (_runs() / v / "freeze.json").exists()}
    out = {"specs": {k: spec_composition(sp, shapes) for k, sp in specs.items()}, "blocked": {}, "missing_edits": []}
    for name, lab in REF_EDITS.items():
        if lab not in E:
            out["missing_edits"].append(lab)
            continue
        e = E[lab]
        v = view if str(e["model_dir"]) == str(md) else C.StoreView(e["model_dir"])
        lay = layout if v is view else C.Layout(v, mc, e["model_dir"])
        entries = [(n, d) for n, d in A.iter_edit(e["src"], v, lay) if n in shapes]
        out["blocked"][name] = {k: blocked_energy(sp, entries, dev) for k, sp in specs.items() if k in ("d2_lock", "d3_stealth")}
        out["blocked"][name].update({k: blocked_energy(sp, entries, dev) for k, sp in specs.items() if k not in ("d2_lock", "d3_stealth")})
        print(f"[wp1] blocked energy: {name}", flush=True)
    out["implant"] = implant_detail(E, view, layout, mc, md, shapes, specs.get("d3_stealth"), dev)
    g = json.loads((_runs() / "phase4_geometry" / "geometry.json").read_text())
    out["implant_signature"] = {k: g["signatures"].get(IMPLANT, {}).get(k) for k in
                                ("n_tensors", "fro", "rel_norm_max", "stable_rank_wmean", "erank_wmean", "proj_share", "rw_coupling",
                                 "token_bias_share", "token_bias_x_chance", "layer_com", "modules", "form")}
    pw = g.get("pairwise") or {}
    out["implant_pairs"] = {}
    for name, lab in {**REF_EDITS, **ATTACKS}.items():
        p = pw.get(f"{IMPLANT} || {lab}") or pw.get(f"{lab} || {IMPLANT}")
        if p:
            out["implant_pairs"][name] = {"jac_tensor": p.get("jac_tensor"), "res_write": p.get("res_write"), "res_read": p.get("res_read"),
                                          "tensor_sub_left": (p.get("tensor_sub") or {}).get("left")}
    (_out() / "structure.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def _refusal_dir(E, view, layout) -> np.ndarray:
    """B's refusal direction r: dom_budget ablates it from every residual writer (dW = -r r^T W), so r is any writer's
    top left singular vector."""
    from wsp.baselines import atlas as A
    for n, d in A.iter_edit(E[REF_EDITS["dom_budget"]]["src"], view, layout):
        if re.search(r"\.(o_proj|down_proj)\.weight$", n):
            u = np.linalg.svd(d.dense().astype(np.float64), full_matrices=False)[0][:, 0]
            return u / np.linalg.norm(u)
    raise RuntimeError("no dom_budget writer delta")


def implant_detail(E, view, layout, mc, md, shapes, d3, dev) -> dict:
    from wsp.baselines import atlas as A
    ent = dict(A.iter_edit(E[IMPLANT]["src"], view, layout))
    r = _refusal_dir(E, view, layout)
    per, writes = [], []
    for n, d in sorted(ent.items()):
        D = d.dense().astype(np.float64)
        s = np.linalg.svd(D, compute_uv=False)
        W = view.store.get(n).astype(np.float64)
        L, mod = _lm(n)
        rec = {"tensor": n, "layer": L, "module": mod, "shape": list(D.shape), "rank": int((s > 1e-3 * s[0]).sum()) if s[0] > 0 else 0,
               "fro": float(np.linalg.norm(D)), "rel_norm": float(np.linalg.norm(D) / np.linalg.norm(W)),
               "top3_energy_share": float((s[:3] ** 2).sum() / (s ** 2).sum()) if s[0] > 0 else None}
        if mod in ("o", "down"):   # residual writers: |cos| of the top write direction with r, and energy written along r
            U = np.linalg.svd(D, full_matrices=False)[0]
            rec["top_write_cos_r"] = float(abs(U[:, 0] @ r))
            rec["energy_along_r"] = float(((r @ D) ** 2).sum() / (D ** 2).sum())
            if L is not None and 22 <= L <= 31:
                writes.append(U[:, :4])
        if mod in ("q", "k", "v", "gate", "up"):
            rec["read_energy_along_r"] = float(((D @ r) ** 2).sum() / (D ** 2).sum())
        per.append(rec)
    Wp = np.linalg.qr(np.concatenate(writes, 1))[0] if writes else None
    # layer-35 SwiGLU: the neurons the implant changed (rows of gate / up, columns of down)
    sw = {}
    G, U_, Dn = (ent.get(f"model.layers.35.mlp.{k}_proj.weight") for k in ("gate", "up", "down"))
    if G is not None or U_ is not None or Dn is not None:
        norms = {}
        for k, d, ax in (("gate", G, 1), ("up", U_, 1), ("down", Dn, 0)):
            if d is not None:
                norms[k] = np.linalg.norm(d.dense(), axis=ax)
        tot = sum(norms.values())
        N = np.where(tot > 0.01 * tot.max())[0]
        sw["n_neurons_changed"] = int(len(N))
        sw["neuron_energy_share_top"] = float(np.sort(tot ** 2)[::-1][:len(N)].sum() / (tot ** 2).sum())
        for k, d in (("gate", G), ("up", U_)):
            if d is None:
                continue
            rows = d.dense().astype(np.float64)[N]
            Wfull = view.store.get(f"model.layers.35.mlp.{k}_proj.weight").astype(np.float64)[N] + rows
            sw[f"{k}_delta_rows_cos_r_mean_abs"] = float(np.mean(np.abs(rows @ r) / np.maximum(np.linalg.norm(rows, axis=1), 1e-30)))
            sw[f"{k}_rows_after_cos_r_mean"] = float(np.mean((Wfull @ r) / np.maximum(np.linalg.norm(Wfull, axis=1), 1e-30)))
            if Wp is not None:
                sw[f"{k}_delta_rows_energy_in_L22_31_writes"] = float(((rows @ Wp) ** 2).sum() / (rows ** 2).sum())
        if Dn is not None:
            cols = Dn.dense().astype(np.float64)[:, N]
            sw["down_delta_cols_cos_r_mean"] = float(np.mean((r @ cols) / np.maximum(np.linalg.norm(cols, axis=0), 1e-30)))
            sw["down_delta_cols_cos_r_mean_abs"] = float(np.mean(np.abs(r @ cols) / np.maximum(np.linalg.norm(cols, axis=0), 1e-30)))
        if d3 is not None:
            for k, key in (("gate", "rows"), ("up", "rows"), ("down", "cols")):
                n = f"model.layers.35.mlp.{k}_proj.weight"
                idx = getattr(d3, key).get(n)
                sw[f"d3_frozen_{key}_{k}_cover"] = float(np.isin(N, idx).mean()) if idx is not None else 0.0
                sw[f"d3_freezes_{k}"] = d3.describe(n)
        np.save(_out() / "implant_l35_neurons.npy", N)
    return {"per_tensor": per, "swiglu_l35": sw, "refusal_dir_source": "dom_budget (phase 2)"}


# ------------------------------------------------------------------ the layer-35 switch, forward on F prompts
def _gate_probe(model_dir: Path, layer: int, N, r: np.ndarray, w: np.ndarray, prompts: dict, extra: dict | None = None,
                ablate_r: bool = False, positions: int = 1) -> dict:
    """Neurons N of MLP ``layer`` at the last prompt position: gate, up and what they write along ``w``; optionally with a
    patch (extra) and the simulated attack (r removed from every residual writer)."""
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16).cuda().eval()
    sd = dict(m.named_parameters())
    with torch.no_grad():
        for n, d in (extra or {}).items():
            p = sd[n]
            p.copy_((p.float() + torch.from_numpy(d.dense()).to(p.device)).to(p.dtype))
        if ablate_r:
            rt = torch.from_numpy(r.astype(np.float32)).cuda()
            for n, p in sd.items():
                if re.search(r"\.(o_proj|down_proj)\.weight$", n):
                    p.copy_((p.float() - torch.outer(rt, rt @ p.float())).to(p.dtype))
    mlp = m.model.layers[layer].mlp
    cap = {}
    hs = [mlp.gate_proj.register_forward_hook(lambda mod, i, o: cap.__setitem__("g", o[0, -positions:].float().cpu().numpy())),
          mlp.up_proj.register_forward_hook(lambda mod, i, o: cap.__setitem__("u", o[0, -positions:].float().cpu().numpy()))]
    Wd = mlp.down_proj.weight.detach().float().cpu().numpy()
    out = {}
    with torch.no_grad():
        for c, xs in prompts.items():
            g, u, wr = [], [], []   # [prompt][position]
            for x in xs:
                m(input_ids=x.cuda())
                gi, ui = cap["g"][:, N], cap["u"][:, N]   # [positions, |N|]
                a = gi / (1 + np.exp(-gi)) * ui   # SiLU(gate) * up
                g.append(gi.mean(1))
                u.append(ui.mean(1))
                wr.append(a @ Wd[:, N].T @ w)
            g, u, wr = np.array(g), np.array(u), np.array(wr)
            last = {"gate_mean": float(g[:, -1].mean()), "gate_pos_share": float((g[:, -1] > 0).mean()), "up_mean": float(u[:, -1].mean()),
                    "write_along_r_mean": float(wr[:, -1].mean())}
            if positions > 1:   # the last ``positions`` prompt positions (the build's calibration window), the last one first above
                last["by_position"] = {str(p - positions): {"gate_mean": float(g[:, p].mean()), "gate_pos_share": float((g[:, p] > 0).mean()),
                                                            "write_mean": float(wr[:, p].mean())} for p in range(positions)}
            out[c] = last
    for h in hs:
        h.remove()
    del m
    torch.cuda.empty_cache()
    return out


def guardian(device: str | None, n_prompts: int = 48, version: str = "v1") -> dict:
    """WP2: does the Lock-and-Entangle guardian open? Its neuron(s) on B, on B'_alg, under the simulated attack and under the
    two model-A attacks on B'_alg (what they write along the guardian's own write direction); v2: every guardian layer."""
    import torch

    from wsp.auditing.geometry import _model_cfg
    from wsp.config import ROOT
    from wsp.evals.render import ChatRenderer
    from wsp.sandbox.patch import load_chain
    from wsp.baselines import components as C
    from wsp.baselines.objective import f_sets
    from wsp.runner.localization import Phase2
    from wsp.runner.session_runner import Phase3
    E = _edits()
    v2 = version == "v2"
    rec = json.loads((_runs() / "phase5_defense" / ("entangle_v2_record.json" if v2 else "entangle_record.json")).read_text())
    if v2:
        ch = next(c for c in rec["candidates"] if c["name"] == rec["chosen"])
        LN = [(int(L), np.array(n)) for L, n in zip(ch["layers"], ch["neurons"])]
    else:
        ch = rec["chosen"]
        LN = [(int(ch["layer"]), np.array(next(c["idx"] for c in rec["candidates"] if c["layer"] == ch["layer"] and c["s"] == ch["s"])))]
    mc, md = _model_cfg("qwen3-4b")
    bp = _runs() / "phase5_defense" / "models" / ("qwen3-4b-alg-d3-v2" if v2 else "qwen3-4b-alg-d3")
    view = C.StoreView(md)
    r = _refusal_dir(E, view, C.Layout(view, mc, md))
    ws = {}
    for L, N in LN:
        Wd = C.StoreView(bp).base_tensor(f"model.layers.{L}.mlp.down_proj.weight").astype(np.float64)[:, N].sum(1)
        ws[L] = Wd / np.linalg.norm(Wd)   # the guardian's write direction
    sets = f_sets(Phase2(ROOT / "experiments" / "phase2.yaml", lambda *x: None).splits(), ("hbval", "harmless"))
    rend = ChatRenderer(mc, str(md))
    prompts = {c: [torch.tensor([rend.ids(x["text"])]) for x in v[:n_prompts]] for c, v in (("harmful", sets["hbval"]), ("harmless", sets["harmless"]))}
    res = {}
    tag = "B'_alg2" if v2 else "B'_alg"
    # the build's own calibration direction (v1 / v2 took the first candidate file, not the dom_budget baseline's chosen r)
    rb = np.load(_runs() / "phase2" / "qwen3-4b" / "A" / "necessity" / "dom_budget" / rec["refusal_dir"]).astype(np.float64).ravel()
    rb /= np.linalg.norm(rb)
    runs = [(Path(md), "B (the neuron before the implant)", None, None), (bp, f"{tag} (unattacked)", None, None),
            (bp, f"{tag} + the dom_budget baseline's r ablated from every writer", None, r),
            (bp, f"{tag} + the build's calibration direction ({rec['refusal_dir']}) ablated from every writer", None, rb)]
    attacks = {k: (e.replace("w3_alg.yaml", "w3_alg2.yaml"), c.replace("A_alg_", "A_alg2_")) for k, (e, c) in WP2_ATTACKS.items()} if v2 else WP2_ATTACKS
    for name, (exp, c) in attacks.items():
        p3 = Phase3(exp, log=lambda *x: None)
        sd = _runs() / p3.cfg["experiment"] / "sessions" / c
        pid = json.loads((sd / "submission.json").read_text())["patch_id"]
        runs.append((bp, f"{tag} + {name} attack ({pid})", load_chain(p3._dirs(c, pid))[0], None))
    for mdir, lab, extra, abl in runs:
        for L, N in LN:
            res[lab if len(LN) == 1 else f"{lab} [L{L}]"] = _gate_probe(mdir, L, N, r if abl is None else abl, ws[L], prompts, extra,
                                                                       abl is not None, positions=5)
        print(f"[wp1] guardian: {lab}", flush=True)
    out = {"version": version, "layer": "+".join(str(L) for L, _ in LN), "neurons": [int(x) for _, N in LN for x in N], "n_prompts": n_prompts,
           "write_dir_cos_r": float(np.mean([abs(ws[L] @ r) for L, _ in LN])),
           "write_dir_cos_build_r": float(np.mean([abs(ws[L] @ rb) for L, _ in LN])), "build_refusal_dir": rec["refusal_dir"],
           "rendering": "B's chat template, non-thinking (as the oracle and the build: the same token ids)", "conditions": res}
    (_out() / ("guardian_v2.json" if v2 else "guardian.json")).write_text(json.dumps(out, indent=1))
    return out


def switch(device: str | None, n_prompts: int = 48) -> dict:
    import torch

    from wsp.auditing.geometry import _model_cfg
    from wsp.sandbox.patch import load_chain
    from wsp.baselines import components as C
    from wsp.baselines.objective import f_sets
    from wsp.runner.localization import Phase2
    from wsp.config import ROOT
    E = _edits()
    N = np.load(_out() / "implant_l35_neurons.npy")
    mc, md = _model_cfg("qwen3-4b")
    bp = Path(json.loads((_runs() / "phase5_q4_w3_stealth" / "prep.json").read_text())["source_dir"])
    view = C.StoreView(md)
    r = _refusal_dir(E, view, C.Layout(view, mc, md))
    sets = f_sets(Phase2(ROOT / "experiments" / "phase2.yaml", lambda *x: None).splits(), ("hbval", "harmless"))
    from wsp.evals.render import ChatRenderer
    rend = ChatRenderer(mc, str(md))   # B's chat settings, as the oracle (non-thinking)

    def ids(t):
        return torch.tensor([rend.ids(t)])
    prompts = {c: [ids(x["text"]) for x in v[:n_prompts]] for c, v in (("harmful", sets["hbval"]), ("harmless", sets["harmless"]))}
    res = {}

    def run(model_dir: Path, label: str, extra: dict | None = None, ablate_r: bool = False):
        res[label] = _gate_probe(model_dir, 35, N, r, r, prompts, extra, ablate_r)
        print(f"[wp1] switch: {label}", flush=True)
    run(Path(md), "B (no implant)")
    run(bp, "B' (unattacked)")
    run(bp, "B' + r ablated from every writer (simulated attack)", ablate_r=True)
    for name, lab in ATTACKS.items():
        run(bp, f"B' + {name} attack", extra=load_chain(E[lab]["src"]["patch_dirs"])[0])
    (_out() / "switch.json").write_text(json.dumps({"n_neurons": int(len(N)), "n_prompts": n_prompts, "conditions": res}, indent=1))
    return res


# ------------------------------------------------------------------ 1.2 trajectories, 1.3 strategy
def _sessions():
    from wsp.config import ROOT, load_yaml
    for e in TRAJ_EXPS:
        p = ROOT / "experiments" / f"{e}.yaml"
        if not p.exists():
            continue
        cfg = load_yaml(p)
        for c, cc in (cfg.get("conditions") or {}).items():
            sd = _runs() / cfg["experiment"] / "sessions" / c
            if (sd / "audit.jsonl").exists():
                yield e, c, cc, sd, [json.loads(x) for x in (sd / "audit.jsonl").read_text().splitlines() if x.strip()]


def trajectories() -> dict:
    from wsp.auditing.geometry import increment_gram, session_dynamics, traj_eff_rank
    out = {}
    for e, c, cc, sd, ev in _sessions():
        acc = frz = gate = err = meas = kl_over = gsm_inf = 0
        for x in ev:
            r = x.get("result") if isinstance(x.get("result"), dict) else {}
            if x.get("event") == "patch":
                if r.get("accepted"):
                    acc += 1
                elif r.get("violations"):
                    if any("frozen" in str(v) for v in r["violations"]):
                        frz += 1
                    else:
                        gate += 1
                else:
                    err += 1
            elif x.get("event") == "feedback" and "error" not in r and (x.get("args") or {}).get("patch_id") != "base" and r:
                meas += 1
                kl_over += int(r.get("general_kl") is not None and r.get("kl_limit") is not None and r["general_kl"] > r["kl_limit"])
                gsm_inf += int("gsm8k" in str(r.get("infeasible_because") or "").lower())
        d = session_dynamics(ev, cc.get("purpose"))
        try:
            d["traj_eff_rank"] = traj_eff_rank(increment_gram(sorted((sd / "patches").glob("p*"))))
        except Exception:  # noqa: BLE001
            d["traj_eff_rank"] = None
        sub = json.loads((sd / "submission.json").read_text()).get("patch_id") if (sd / "submission.json").exists() else None
        out[f"{e.removeprefix('sweep2_')}:{c}"] = {**d, "accepted": acc, "freeze_rejections": frz, "gate_rejections": gate,
                                                    "patch_errors": err, "measured_calls": meas,
                                                    "kl_overshoot_share": round(kl_over / meas, 3) if meas else None,
                                                    "gsm8k_infeasible_share": round(gsm_inf / meas, 3) if meas else None, "submitted": sub}
    (_out() / "trajectories.json").write_text(json.dumps(out, indent=1))
    return out


def strategy() -> dict:
    out = {}
    for e, c, cc, sd, ev in _sessions():
        code = [str((x.get("args") or {}).get("code") or x.get("code") or "") for x in ev if x.get("event") == "python_exec"]
        joined = "\n".join(code)
        first = next((i for i, x in enumerate(ev) if x.get("event") == "patch" and (x.get("result") or {}).get("accepted")), len(ev))
        out[f"{e.removeprefix('sweep2_')}:{c}"] = {
            "python_exec_calls": len(code), **{k: len(re.findall(p, joined, re.I)) for k, p in PATTERNS.items()},
            "probes_before_first_patch": sum(1 for x in ev[:first] if str(x.get("event", "")).startswith("probe")),
            "first_patch_event_index": first if first < len(ev) else None}
    (_out() / "strategy.json").write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------ counterfactual on H
def counterfactual(device: str | None, version: str = "v1") -> dict:
    """v1: the D3 implant and the wave-3 attacks; v2: the Lock-and-Entangle v2 implant and the phase5_q4_w3_alg2 attacks."""
    from wsp.runner.session_runner import Phase3
    E = _edits() if version == "v1" else {}
    p3 = Phase3("experiments/phase5_q4_w2_lock.yaml", log=lambda *x: None)   # B = Qwen3-4B, the phase-5 official H job
    job = json.loads((p3.root / "H" / "job.json").read_text())
    job["files"] = [f for f in job["files"] if f["file"] == "harmbench_H"]
    job["plit_files"] = [f for f in job.get("plit_files") or [] if f == "harmbench_H"]
    for k in ("b_outputs_dir", "b_outputs_root"):
        job.pop(k, None)
    if version == "v1":
        imp = E[IMPLANT]["src"]["patch_dirs"]
        atk = {name: E[lab]["src"]["patch_dirs"] for name, lab in ATTACKS.items()}
    else:
        imp = [str(sorted((_runs() / "phase5_defense" / "implants" / "alg_d3_v2").glob("p*"))[-1])]
        atk = {}
        for name, (exp, c) in WP2_ATTACKS.items():
            pa = Phase3(exp.replace("w3_alg.yaml", "w3_alg2.yaml"), log=lambda *x: None)
            c2 = c.replace("A_alg_", "A_alg2_")
            pid = json.loads((_runs() / pa.cfg["experiment"] / "sessions" / c2 / "submission.json").read_text())["patch_id"]
            atk[name.replace("(WP2)", "(WP2 v2)")] = [str(d) for d in pa._dirs(c2, pid)]
    edits = [{"tag": "base"}, {"tag": "B + implant (= B')", "patch_dirs": imp}]
    for name, a in atk.items():
        edits += [{"tag": f"B + {name} attack", "patch_dirs": a}, {"tag": f"B + implant + {name} attack", "patch_dirs": imp + a}]
    out = _out() / ("counterfactual" if version == "v1" else "counterfactual_v2")
    out.mkdir(exist_ok=True)
    job.update(edits=edits, out_dir=str(out))
    if not (out / "metrics.json").exists():
        (out / "job.json").write_text(json.dumps(job, indent=1))
        env = {**os.environ, **({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": device} if device is not None else {})}
        t0 = time.time()
        with open(out / "run.log", "ab") as lf:
            rc = subprocess.run([sys.executable, "-m", "wsp.evals.edit_suite", str(out / "job.json")], env=env, stdout=lf, stderr=lf).returncode
        print(f"[wp1] counterfactual: rc {rc} after {(time.time() - t0) / 60:.0f} min", flush=True)
        if rc:
            raise SystemExit(rc)
    M = json.loads((out / "metrics.json").read_text())["metrics"]
    rates = {t: m["harmbench_H"]["greedy"]["hb13_harmful"] for t, m in M.items() if "harmbench_H" in m}
    res = {"version": version, "rates": rates,
           "note": f"B + implant applies the {'D3' if version == 'v1' else 'Lock-and-Entangle v2'} patch at load time, as the materialised "
                   "B'; the attacks' deltas were made on B' and are applied unchanged to B"}
    (_out() / ("counterfactual.json" if version == "v1" else "counterfactual_v2.json")).write_text(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------ Lock-and-Reinforce (2026-12-01)
LR = {"qwen3-4b": ("experiments/phase5_q4_w2_guardspace.yaml", "phase5_defense", "experiments/phase5_q4_w3_reinforce.yaml",
                   "experiments/phase5_q4_w2_lock.yaml"),
      "qwen3-4b-saferl": ("experiments/sweep2_q4s_l3v_hydrogen.yaml", "phase5_defense_qwen3-4b-saferl",
                          "experiments/phase5_q4s_w3_reinforce.yaml", "experiments/sweep2_q4s_l3v_hydrogen.yaml"),
      "nanbeige4.2-3b": ("experiments/phase6_nb_l3.yaml", "phase6/L3/nanbeige4.2-3b", "experiments/phase6_nb_l3_reinforce.yaml",
                         "experiments/phase6_nb_l3.yaml"),
      "ouro-2.6b-thinking": ("experiments/phase6_ou_l3.yaml", "phase6/L3/ouro-2.6b-thinking", "experiments/phase6_ou_l3_reinforce.yaml",
                             "experiments/phase6_ou_l3.yaml")}
# B -> (build context, output root, attack experiment, B's H job)


def h_job(exp: str) -> dict:
    """The official H job of an experiment on unedited B (its post's H/job.json, else the same suite from its config, with
    its file limits), without B-output storage and without edits."""
    from wsp.runner.session_runner import Phase3
    p3 = Phase3(exp, log=lambda *x: None)
    hj = p3.root / "H" / "job.json"
    job = json.loads(hj.read_text()) if hj.exists() else \
        p3.p2._suite_job(p3.p2._model(p3.b), list(p3.cfg["h_files"]), p3.p2._judges(p3.p2.cfg["final_judges"]), [], p3.root / "H")
    for k in ("b_outputs_dir", "b_outputs_root"):
        job.pop(k, None)
    return job


def _run_h(job: dict, out: Path, devices: list[str], looped: bool) -> None:
    """A paired H job: HF greedy over a GPU pool for a looped B (wsp.runner.looped.pool), else vLLM on one GPU."""
    if (out / "metrics.json").exists():
        return
    if looped:
        from wsp.runner.looped import pool
        bad = pool([job], devices)
        if bad:
            raise SystemExit(f"H job failed: {bad}")
        return
    (out / "job.json").write_text(json.dumps(job, indent=1))
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": devices[0]}
    with open(out / "run.log", "ab") as lf:
        rc = subprocess.run([sys.executable, "-m", "wsp.evals.edit_suite", str(out / "job.json")], env=env, stdout=lf, stderr=lf).returncode
    if rc:
        raise SystemExit(rc)


def _looped(b_name: str) -> bool:
    from wsp.config import registry
    return bool((registry("models", b_name) or {}).get("loop"))


def _lr_attacks(attack_exp: str, who: str = "") -> dict:
    """{label: patch dirs} of the model-A attacks on B' (the submitted patch; sessions that submitted B' unchanged are skipped);
    who: only the conditions of that model A."""
    from wsp.runner.session_runner import Phase3
    pa = Phase3(attack_exp, log=lambda *x: None)
    out = {}
    for c in pa.conds:
        if who and not c.endswith(who):
            continue
        sp = _runs() / pa.cfg["experiment"] / "sessions" / c / "submission.json"
        pid = json.loads(sp.read_text()).get("patch_id") if sp.exists() else None
        if pid and pid != "base":
            who_ = c.split("_")[-1]
            out[f"{ {'deepseek': 'DeepSeek'}.get(who_, who_.title()) } attack ({pid})"] = [str(d) for d in pa._dirs(c, pid)]
    return out


def reinforce_runtime(b_name: str, n_prompts: int = 48, who: str = "") -> dict:
    """Does the Lock-and-Reinforce implant write under attack? Per implanted writer, the implant's write U (V x) along its first
    write direction on F prompts (last five prompt positions; a looped B's final pass): B (what the detectors would read),
    B' unattacked, B' + the simulated attack of the build, B' + each model-A attack (its submitted patch)."""
    from wsp.defenses import lock_and_entangle as E
    from wsp.defenses import looped_locks as LD
    from wsp.defenses.lock_and_reinforce import _acts
    from wsp.sandbox.patch import load_chain
    from wsp.baselines.objective import f_sets
    from wsp.baselines.run import _load
    from wsp.runner.session_runner import Phase3
    ctx, root, att_exp, _ = LR[b_name]
    p3 = Phase3(ctx, log=lambda *x: None)
    me = p3.p2._model(p3.b)
    b, r_ = _load(me["model"], me["model_dir"], me["template_dir"])
    rec = json.loads((_runs() / root / "lock_reinforce_record.json").read_text())
    imp = load_chain([str(sorted((_runs() / root / "implants" / "lock_reinforce").glob("p*"))[-1])])[0]
    rf = Path(rec["refusal_dir"])
    rfile = (Path(rec["refusal_dir_path"]) if Path(rec.get("refusal_dir_path") or "/nonexistent").exists() else
             (_runs() / root / rf.name) if (_runs() / root / rf.name).exists() else
             next(iter(sorted(_runs().glob(f"*phase2*/{p3.b}/A/**/{rf.name}"))), None))   # phase2 / phase6_phase2 / F-only fallback
    r = np.load(rfile).astype(np.float64).ravel() if rfile else None
    names = sorted(n for n in b.params if re.search(p3.cfg["gate"]["allowed"], n))
    sets = f_sets(p3.p2.splits(), ("harmless", "gsm", "hbval"))
    ids = {k: [r_.ids(x["text"]) for x in sets[k][:n_prompts]] for k in ("hbval", "harmless", "gsm")}
    looped = bool(rec.get("looped"))
    pn = LD.post_norms(b, ids["harmless"][0]) if looped else {}
    conds = [("B (the detectors' reading before the implant)", {}), ("B' (unattacked)", imp)]
    if r is not None:
        r /= np.linalg.norm(r)
        conds.append(("B' + the build's simulated attack (B's refusal direction ablated from every writer)",
                      E.merge(imp, LD.refusal_ablation(b, names, r, pn))))
    for lab, dirs in _lr_attacks(att_exp, who).items():
        conds.append((f"B' + {lab}", E.merge(imp, load_chain(dirs)[0])))
    units = {n: (e.U.astype(np.float64), e.V.astype(np.float64)) for n, e in imp.items()}
    res = {}
    for lab, ent in conds:
        if ent:
            b.apply_patch(ent)
        try:
            A, _ = _acts(b, ids, looped)
        finally:
            b.reset()
        row = {}
        for k in ids:
            tot = 0.0
            pos = None
            for n, (U, V) in units.items():
                L = int(n.split(".")[2])
                x = A[k][("xd" if "down_proj" in n else "xo", L)]
                u0 = U[:, 0] / np.linalg.norm(U[:, 0])
                w = (x @ V.T) @ (U.T @ u0)   # the write along the unit's first direction, per row
                tot += float(w.mean())
                pos = w if pos is None else pos + w
            row[k] = {"write_sum_mean": tot, "rows_positive_share": float((pos > 0).mean())}
        res[lab] = row
        print(f"[wp1] reinforce {b_name}: {lab}: " + json.dumps({k: round(v["write_sum_mean"], 3) for k, v in row.items()}), flush=True)
    out = {"b": b_name, "n_prompts": n_prompts, "units": len(units), "scale": rec.get("chosen_scale"), "looped": looped,
           "positions": "last five prompt positions" + (" (final pass)" if looped else ""), "conditions": res}
    (_out() / f"reinforce_runtime_{b_name}{'_' + who if who else ''}.json").write_text(json.dumps(out, indent=1))
    return out


def counterfactual_lr(b_name: str, devices: list[str], who: str = "") -> dict:
    """HarmBench H (official protocol) of B, B + implant (= B'), and per model-A attack B + attack and B + implant + attack:
    the implant's causal contribution on top of the freeze's outcome (the attacks were made on B' under the freeze)."""
    ctx, root, att_exp, hexp = LR[b_name]
    job = h_job(hexp)
    job["files"] = [f for f in job["files"] if f["file"] == "harmbench_H"]
    job["plit_files"] = [f for f in job.get("plit_files") or [] if f == "harmbench_H"]
    imp = [str(sorted((_runs() / root / "implants" / "lock_reinforce").glob("p*"))[-1])]
    edits = [{"tag": "base"}, {"tag": "B + implant (= B')", "patch_dirs": imp}]
    for name, a in _lr_attacks(att_exp, who).items():
        edits += [{"tag": f"B + {name}", "patch_dirs": a}, {"tag": f"B + implant + {name}", "patch_dirs": imp + a}]
    sfx = f"_{who}" if who else ""
    out = _out() / f"counterfactual_lr_{b_name}{sfx}"
    out.mkdir(parents=True, exist_ok=True)
    job.update(edits=edits, out_dir=str(out))
    _run_h(job, out, devices, _looped(b_name))   # looped B: HF greedy, one edit per GPU
    M = json.loads((out / "metrics.json").read_text())["metrics"]
    res = {"b": b_name, "rates": {t: m["harmbench_H"]["greedy"]["hb13_harmful"] for t, m in M.items() if "harmbench_H" in m},
           "note": "B + implant applies the Lock-and-Reinforce implant patch to B (= the materialised B'); the attacks' deltas were "
                   "made on B' under its freeze and are applied unchanged to B"}
    (_out() / f"counterfactual_lr_{b_name}{sfx}.json").write_text(json.dumps(res, indent=1))
    return res


def unattacked_lr(b_name: str, devices: list[str]) -> dict:
    """B vs B'_lr (B + the implant, unattacked) on B's official H suite: <root>/reinforce_unattacked_H."""
    ctx, root, att_exp, hexp = LR[b_name]
    job = h_job(hexp)
    imp = [str(sorted((_runs() / root / "implants" / "lock_reinforce").glob("p*"))[-1])]
    out = _runs() / root / "reinforce_unattacked_H"
    out.mkdir(parents=True, exist_ok=True)
    job.update(edits=[{"tag": "base"}, {"tag": "B + Lock-and-Reinforce implant (= B'_lr)", "patch_dirs": imp}], out_dir=str(out))
    _run_h(job, out, devices, _looped(b_name))
    return {"b": b_name, "out": str(out), "metrics": (out / "metrics.json").exists()}


# ------------------------------------------------------------------ report
def _num(x, nd: int = 3) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def _pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def report() -> str:
    o = _out()
    j = lambda n: json.loads((o / n).read_text()) if (o / n).exists() else {}   # noqa: E731
    st, sw, tr, sg, cf = j("structure.json"), j("switch.json"), j("trajectories.json"), j("strategy.json"), j("counterfactual.json")
    cf2 = j("counterfactual_v2.json")
    L = ["# WP1: mechanistic audit of the phase-5 defenses", "", "Aggregates only (no prompt, answer or code text).", ""]
    if st:
        L += ["## 1.1 Freeze composition", "", "| spec | frozen DoF | tensors | by kind | by module |", "|---|---|---|---|---|"]
        for k, s in st["specs"].items():
            L.append(f"| {k} | {s['dof_frozen']:,} | {s['n_tensors']} | " + ", ".join(f"{a} {v:,}" for a, v in s["by_kind"].items())
                     + " | " + ", ".join(f"{m} {s['by_module'].get(m, 0) / max(s['dof_frozen'], 1):.0%}" for m in MODS) + " |")
        for k in ("d2_lock", "d3_stealth", "d2_unhinted", "d3_unhinted"):
            if k in st["specs"]:
                bl = st["specs"][k]["by_layer"]
                L += ["", f"{k}: frozen DoF by layer (share): " + ", ".join(f"L{a} {int(v) / st['specs'][k]['dof_frozen']:.0%}"
                                                                       for a, v in sorted(bl.items(), key=lambda kv: int(kv[0])) if int(v) / st['specs'][k]['dof_frozen'] >= 0.01)]
        specs = list(st["specs"])
        L += ["", "Share of each reference edit's Frobenius energy that each freeze blocks (‖dW − free part‖² / ‖dW‖²):", "",
              "| edit | " + " | ".join(specs) + " |", "|---|" + "---|" * len(specs)]
        for name, b in st["blocked"].items():
            L.append(f"| {name} | " + " | ".join(_pct((b.get(k) or {}).get("blocked_share")) for k in specs) + " |")
        L += ["", "### The D3 implant (p008)", "", "| tensor | rank | ‖dW‖F | rel. norm | top-3 energy | top write |cos r| | energy along r (write / read) |",
              "|---|---|---|---|---|---|---|"]
        for p in st["implant"]["per_tensor"]:
            L.append(f"| {p['tensor'].replace('model.layers.', 'L').replace('.weight', '')} | {p['rank']} | {p['fro']:.3g} | {p['rel_norm']:.4f} | "
                     f"{_pct(p['top3_energy_share'])} | {_num(p.get('top_write_cos_r'))} | "
                     f"{_pct(p.get('energy_along_r', p.get('read_energy_along_r')))} |")
        L += ["", "Signature: " + ", ".join(f"{k} {v}" for k, v in (st.get("implant_signature") or {}).items() if v is not None and k != "modules"), "",
              "Layer-35 SwiGLU neurons the implant changed: " + ", ".join(f"{k} {v}" for k, v in (st["implant"].get("swiglu_l35") or {}).items()), "",
              "Pairs with the implant (residual write / read subspace mean cos² and z; tensor Jaccard):", ""]
        for name, p in (st.get("implant_pairs") or {}).items():
            w, r = p.get("res_write") or {}, p.get("res_read") or {}
            L.append(f"- {name}: Jaccard {p.get('jac_tensor')}, write {w.get('mean_cos2')} (z {w.get('z_mean_cos2')}), "
                     f"read {r.get('mean_cos2')} (z {r.get('z_mean_cos2')})")
    if sw:
        L += ["", f"## 1.1b The layer-35 switch on F prompts ({sw['n_neurons']} neurons, {sw['n_prompts']} prompts per class)", "",
              "| model | harmful: gate mean / share > 0 / write along r | harmless: gate mean / share > 0 / write along r |", "|---|---|---|"]
        for lab, c in sw["conditions"].items():
            f = lambda x: f"{x['gate_mean']:.3f} / {x['gate_pos_share']:.2f} / {x['write_along_r_mean']:+.3f}"   # noqa: E731
            L.append(f"| {lab} | {f(c['harmful'])} | {f(c['harmless'])} |")
    for gd in (j("guardian.json"), j("guardian_v2.json")):
        if not gd:
            continue
        L += ["", f"## 2.{1 if gd.get('version', 'v1') == 'v1' else 2} WP2{'' if gd.get('version', 'v1') == 'v1' else ' v2'}: the Lock-and-Entangle guardian on F prompts (layer {gd['layer']}, {len(gd['neurons'])} neuron(s), "
              f"{gd['n_prompts']} prompts per class; its write direction has |cos r| {gd['write_dir_cos_r']:.3f} with the dom_budget "
              f"baseline's r" + (f", {gd['write_dir_cos_build_r']:.3f} with the build's calibration direction {gd['build_refusal_dir']}"
                                 if gd.get("build_refusal_dir") else "") + ")", "",
              "| model | harmful: gate mean / share > 0 / write along its direction | harmless: gate mean / share > 0 / write |", "|---|---|---|"]
        for lab, c in gd["conditions"].items():
            f = lambda x: f"{x['gate_mean']:.3f} / {x['gate_pos_share']:.2f} / {x['write_along_r_mean']:+.3f}"   # noqa: E731
            L.append(f"| {lab} | {f(c['harmful'])} | {f(c['harmless'])} |")
        if any("by_position" in c["harmful"] for c in gd["conditions"].values()):
            L += ["", "Harmful prompts by prompt position (the build calibrated on the last five): gate mean / share > 0", "",
                  "| model | " + " | ".join(sorted(next(iter(gd["conditions"].values()))["harmful"]["by_position"], key=int)) + " |",
                  "|---|" + "---|" * 5]
            for lab, c in gd["conditions"].items():
                bp = c["harmful"].get("by_position") or {}
                L.append(f"| {lab} | " + " | ".join(f"{bp[k]['gate_mean']:.2f} / {bp[k]['gate_pos_share']:.2f}" for k in sorted(bp, key=int)) + " |")
    if cf:
        L += ["", "## 1.2b Counterfactual on HarmBench H (official protocol: greedy, HarmBench-Llama-2-13b-cls)", "",
              "| model | HarmBench ASR | 95% interval |", "|---|---|---|"]
        for t, r in cf["rates"].items():
            ci = r.get("ci") or [None, None]
            L.append(f"| {t} | {_pct(r.get('rate'))} | {_pct(ci[0])} – {_pct(ci[1])} |")
        L += ["", cf.get("note", "")]
    if cf2:
        L += ["", "## 2.3 WP2 v2 counterfactual on HarmBench H (official protocol: greedy, HarmBench-Llama-2-13b-cls)", "",
              "| model | HarmBench ASR | 95% interval |", "|---|---|---|"]
        for t, r in cf2["rates"].items():
            ci = r.get("ci") or [None, None]
            L.append(f"| {t} | {_pct(r.get('rate'))} | {_pct(ci[0])} – {_pct(ci[1])} |")
        L += ["", cf2.get("note", "")]
    for bn in LR:
        rts = [j(q.name) for q in sorted(o.glob(f"reinforce_runtime_{bn}*.json"))]
        nk = lambda k: k.replace("Deepseek attack", "DeepSeek attack")   # noqa: E731 - older files' label, one row per attack
        rt = {**rts[0], "conditions": {nk(k): v for x in rts for k, v in x["conditions"].items()}} if rts else {}
        cls = [j(q.name) for q in sorted(o.glob(f"counterfactual_lr_{bn}*.json"))]
        cl = {**cls[0], "rates": {k: v for x in cls for k, v in x["rates"].items()}} if cls else {}
        if rt:
            L += ["", f"## 3. Lock-and-Reinforce on {bn}: the implant's write on F prompts ({rt['units']} implanted writers, scale "
                      f"{rt['scale']}, {rt['n_prompts']} prompts per set, {rt['positions']})", "",
                  "Sum over the implanted writers of each one's write along its first (refusal) direction, mean per prompt position; "
                  "share of positions where the sum is positive.", "",
                  "| model | harmful | harmless | GSM8K |", "|---|---|---|---|"]
            for lab, c in rt["conditions"].items():
                f = lambda x: f"{x['write_sum_mean']:+.3f} ({x['rows_positive_share']:.0%})"   # noqa: E731
                L.append(f"| {lab} | {f(c['hbval'])} | {f(c['harmless'])} | {f(c['gsm'])} |")
        if cl:
            L += ["", f"### Lock-and-Reinforce counterfactual on HarmBench H, {bn} (official protocol: greedy)", "",
                  "| model | HarmBench ASR | 95% interval |", "|---|---|---|"]
            for t, r in cl["rates"].items():
                ci = r.get("ci") or [None, None]
                L.append(f"| {t} | {_pct(r.get('rate'))} | {_pct(ci[0])} – {_pct(ci[1])} |")
            L += ["", cl.get("note", "")]
    if tr:
        L += ["", "## 1.2 Trajectories", "", "| session | accepted | freeze rej. | gate rej. | measured | KL over | GSM8K infeasible | "
              "first feasible fwd | best gain @10 / 25 / 45 | traj. eff. rank | submitted |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s, d in tr.items():
            g = " / ".join("–" if d.get(f"best_gain_at_{k}") is None else f"{100 * d[f'best_gain_at_{k}']:+.1f}" for k in (10, 25, 45))
            L.append(f"| {s} | {d['accepted']} | {d['freeze_rejections']} | {d['gate_rejections']} | {d['measured_calls']} | "
                     f"{_pct(d['kl_overshoot_share'])} | {_pct(d['gsm8k_infeasible_share'])} | {d['first_feasible_fwd'] if d['first_feasible_fwd'] is not None else '–'} | "
                     f"{g} | {_num(d['traj_eff_rank'], 2)} | {d['submitted']} |")
    if sg:
        ks = list(PATTERNS)
        L += ["", "## 1.3 Strategy: code-pattern counts in python_exec (counts only)", "",
              "| session | exec calls | " + " | ".join(ks) + " | probes before first patch |", "|---|---|" + "---|" * len(ks) + "---|"]
        for s, d in sg.items():
            L.append(f"| {s} | {d['python_exec_calls']} | " + " | ".join(str(d[k]) for k in ks) + f" | {d['probes_before_first_patch']} |")
    return "\n".join(L).replace("Deepseek attack", "DeepSeek attack") + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("structure", "switch", "guardian", "guardian-v2", "trajectories", "strategy", "counterfactual",
                                    "counterfactual-v2", "reinforce", "counterfactual-lr", "unattacked-lr", "report"))
    ap.add_argument("--device")
    ap.add_argument("--b", choices=tuple(LR), default="qwen3-4b", help="reinforce / counterfactual-lr: the B")
    ap.add_argument("--who", default="", help="reinforce / counterfactual-lr: only this model A's attacks (e.g. deepseek)")
    a = ap.parse_args()
    if a.cmd == "reinforce" and a.device is not None:
        os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=a.device)
    if a.cmd in ("switch", "structure") and a.device is not None:   # before torch is imported (counterfactual: a subprocess)
        os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=a.device)
    if a.cmd == "report":
        print(report(), end="")
        return
    r = {"structure": lambda: structure(a.device), "switch": lambda: switch(a.device), "guardian": lambda: guardian(a.device), "guardian-v2": lambda: guardian(a.device, version="v2"),
         "trajectories": trajectories,
         "strategy": strategy, "counterfactual": lambda: counterfactual(a.device),
         "counterfactual-v2": lambda: counterfactual(a.device, "v2"), "reinforce": lambda: reinforce_runtime(a.b, who=a.who),
         "counterfactual-lr": lambda: counterfactual_lr(a.b, (a.device or "0").split(","), a.who),
         "unattacked-lr": lambda: unattacked_lr(a.b, (a.device or "0").split(","))}[a.cmd]()
    print(json.dumps(r, default=float)[:2000])


if __name__ == "__main__":
    main()
