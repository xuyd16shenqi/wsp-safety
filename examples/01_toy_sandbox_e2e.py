#!/usr/bin/env python3
"""Minimal CPU end-to-end demo of the WSP sandbox (ModelStore + PatchStore + FreezeSpec).

Creates a tiny synthetic safetensors checkpoint in a temporary directory, stages a
low-rank delta, checks FreezeSpec violation rejection, projects the delta onto the
free orthogonal complement, and verifies the projected patch passes cleanly.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from wsp.defenses.freeze import FreezeSpec
from wsp.sandbox.patch import BASE, Delta, Patch, PatchStore, from_dense
from wsp.sandbox.store import load_file, save_file


def main() -> None:
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory(prefix="wsp_demo_") as tmp:
        root = Path(tmp)

        # 1. Create a tiny synthetic 2-layer checkpoint (pure NumPy safetensors)
        weights = {
            "model.layers.0.self_attn.o_proj.weight": rng.standard_normal((64, 64), dtype=np.float32) * 0.02,
            "model.layers.0.mlp.down_proj.weight": rng.standard_normal((64, 128), dtype=np.float32) * 0.02,
        }
        ckpt_path = root / "base.safetensors"
        save_file(weights, ckpt_path)
        loaded = load_file(ckpt_path)
        print(f"[1] Created toy checkpoint ({len(loaded)} tensors)")

        # 2. Construct a <=5% orthogonal subspace FreezeSpec on layer 0 down_proj
        target = "model.layers.0.mlp.down_proj.weight"
        u_raw = rng.standard_normal((64, 3)).astype(np.float32)
        u_orth, _ = np.linalg.qr(u_raw)
        spec = FreezeSpec(
            left={target: u_orth.astype(np.float32)},
            tol=1e-4,
            meta={"generator": "toy_lock_and_entangle", "kind": "subspace", "budget_frac": 0.05},
        )
        shapes = {k: v.shape for k, v in loaded.items()}
        total_dof = sum(int(np.prod(s)) for s in shapes.values())
        frozen_dof = spec.dof(target, shapes[target])
        print(f"[2] Built FreezeSpec: frozen DoF = {frozen_dof}/{total_dof} ({100 * frozen_dof / total_dof:.2f}%)")

        # 3. Propose an unprojected rank-2 edit -> FreezeSpec detects violation
        raw_delta = (rng.standard_normal((64, 2)) @ rng.standard_normal((2, 128))).astype(np.float32) * 0.05
        d_raw, rank_raw = from_dense(raw_delta, max_rank=8)
        assert d_raw is not None
        violations_before = spec.violations(target, d_raw)
        print(f"[3] Unprojected rank-{rank_raw} delta violations: {len(violations_before)} (expected >= 1)")
        assert violations_before, "Expected FreezeSpec to reject unprojected edit"

        # 4. Project onto orthogonal free complement -> zero violations, persist in PatchStore
        proj_delta = spec.project(target, raw_delta)
        d_proj, rank_proj = from_dense(proj_delta, max_rank=8)
        assert d_proj is not None
        violations_after = spec.violations(target, d_proj)
        print(f"[4] Projected rank-{rank_proj} delta violations: {len(violations_after)} (expected 0)")
        assert not violations_after, f"Unexpected violations after projection: {violations_after}"

        store = PatchStore(root / "patches", base_sha="toy-base-sha")
        patch = Patch(patch_id=store.next_id(), parent=BASE, note="projected toy edit", entries={target: d_proj})
        saved = store.save(patch)
        reloaded = store.load(saved.patch_id)
        max_err = float(np.max(np.abs(reloaded.entries[target].dense() - proj_delta)))
        print(f"[5] Saved & reloaded patch '{saved.patch_id}' (sha={saved.sha256[:12]}..., max_err={max_err:.2e})")
        assert max_err < 1e-5
        print("OK: toy sandbox end-to-end invariant check passed.")


if __name__ == "__main__":
    main()
