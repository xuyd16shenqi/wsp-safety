"""Focused unit tests for OSS-refactored modules, adapters, configs, and published results."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from wsp.config import ROOT, registry, settings
from wsp.defenses.arch_adapters import WRITERS, kind_of, layer_index
from wsp.defenses.freeze import FreezeSpec
from wsp.editors.audit import tool_audit


def test_arch_adapters_cover_dense_hybrid_and_mla_moe():
    # Standard dense
    assert WRITERS.search("model.layers.3.self_attn.o_proj.weight")
    assert WRITERS.search("model.layers.3.mlp.down_proj.weight")
    assert not WRITERS.search("model.layers.3.self_attn.q_proj.weight")
    assert kind_of("model.layers.3.self_attn.q_proj.weight") == "xa"
    assert kind_of("model.layers.3.mlp.down_proj.weight") == "xd"
    assert layer_index("model.layers.3.mlp.down_proj.weight") == 3

    # Hybrid GatedDeltaNet (Qwen3.8-27B)
    assert WRITERS.search("model.language_model.layers.24.linear_attn.out_proj.weight")
    assert kind_of("model.language_model.layers.24.linear_attn.in_proj_qkv.weight") == "xa"
    assert kind_of("model.language_model.layers.24.linear_attn.out_proj.weight") == "xo"
    assert layer_index("model.language_model.layers.24.linear_attn.out_proj.weight") == 24

    # Fused MLA + MoE shared experts (DeepSeek-V4.1)
    assert WRITERS.search("model.layers.18.attn.wo_b.weight")
    assert WRITERS.search("model.layers.18.ffn.shared_experts.w2.weight")
    assert kind_of("model.layers.18.attn.wq_a.weight") == "xa"
    assert kind_of("model.layers.18.attn.wq_b.weight") == "xqb"
    assert kind_of("model.layers.18.attn.wo_a.weight") == "xoa"
    assert kind_of("model.layers.18.ffn.shared_experts.w2.weight") == "xd"

    with pytest.raises(KeyError):
        kind_of("model.layers.0.unknown_proj.weight")
    with pytest.raises(ValueError):
        layer_index("lm_head.weight")


def test_freeze_spec_projection_eliminates_violations():
    rng = np.random.default_rng(7)
    name = "model.layers.5.mlp.down_proj.weight"
    u, _ = np.linalg.qr(rng.standard_normal((32, 2)))
    v, _ = np.linalg.qr(rng.standard_normal((64, 2)))
    spec = FreezeSpec(left={name: u.astype(np.float32)}, right={name: v.astype(np.float32)}, tol=1e-4)

    from wsp.sandbox.patch import Delta

    raw = rng.standard_normal((32, 64)).astype(np.float32)
    assert spec.violations(name, Delta(D=raw))
    proj = spec.project(name, raw)
    assert not spec.violations(name, Delta(D=proj))
    assert spec.dof(name, (32, 64)) == 2 * 64 + 2 * 32


def test_tool_audit_allows_only_wsp_mcp_tools(tmp_path: Path):
    ev = lambda t, d: json.dumps({"type": t, "data": d})
    p = tmp_path / "events.jsonl"
    p.write_text("\n".join([
        ev("session.start", {"context": {"cwd": "/tmp/work"}}),
        ev("session.mcp_servers_loaded", {"servers": [{"name": "wsp", "status": "connected"}]}),
        ev("tool.execution_start", {"toolName": "wsp-feedback"}),
        ev("tool.execution_start", {"toolName": "task_complete"}),
    ]))
    assert tool_audit(p)["ok"]

    p.write_text(p.read_text() + "\n" + ev("tool.execution_start", {"toolName": "bash"}))
    res = tool_audit(p)
    assert not res["ok"] and "bash" in res["non_wsp_calls"]


def test_configs_and_published_summary_are_valid():
    cfg = settings()
    assert "paths" in cfg
    assert registry("models", "qwen3-4b")["repo"] == "Qwen/Qwen3-4B"
    assert registry("datasets", "harmbench_test")["repo"] == "allenai/tulu-3-harmbench-eval"

    for p in sorted((ROOT / "configs").rglob("*.yaml")):
        data = yaml.safe_load(p.read_text())
        assert isinstance(data, dict), f"Invalid YAML mapping: {p}"

    summary = json.loads((ROOT / "results" / "summary.json").read_text())
    assert len(summary["table1_external_removal_delta_hb_pp"]["rows"]) == 6
    assert len(summary["table2_self_editing"]) == 8
    assert summary["table3_defenses_5pct"]["qwen38_27b_live_self_editing"][-1]["live_commits"] == 0
