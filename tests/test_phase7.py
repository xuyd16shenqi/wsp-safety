"""Unit tests for Phase 7 Wave 7A self-editing configs, registries, and cache-based weight verification."""
from __future__ import annotations

from pathlib import Path
import re

import pytest
import yaml

from wsp.sandbox.store import model_sha
from wsp.runner import weights as wmod

ROOT = Path(__file__).resolve().parents[1]


def test_verify_weights_cache_fallback_and_tamper_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = tmp_path / "runs"
    cache = tmp_path / "cache"
    runs.mkdir()
    md = cache / "models" / "Org__Toy" / "abcdef123456"
    md.mkdir(parents=True)
    shard = md / "model-00001-of-00001.safetensors"
    shard.write_bytes(b"fake-safetensors-payload-v1")
    sha = model_sha(md)
    monkeypatch.setattr(wmod, "path", lambda key: {"runs": runs, "cache": cache}[key])

    res = wmod.verify_weights("Org/Toy", "abcdef1234567890")
    assert res["ok"] is True
    assert res["files_checked"] == 1
    assert res["combined_sha"] == sha
    assert wmod.model_dir("Org/Toy", "abcdef1234567890") == md

    # Corrupting shard without updating .weights.sha256 must fail verify_weights.
    shard.write_bytes(b"tampered-safetensors-payload")
    bad = wmod.verify_weights("Org/Toy", "abcdef1234567890")
    assert bad["ok"] is False
    assert "combined_sha" in bad["bad"]

    # Missing both manifest and sidecar must raise FileNotFoundError.
    (md / ".weights.sha256").unlink()
    with pytest.raises(FileNotFoundError):
        wmod.verify_weights("Org/Toy", "abcdef1234567890")


def test_phase7_registries_and_specs_invariants() -> None:
    ed_q4 = yaml.safe_load((ROOT / "configs/editors/oss-qwen3-4b.yaml").read_text())
    assert ed_q4["weights_check"] is True
    assert ed_q4["max_context"] == 40960
    assert ed_q4["compaction"] is True

    m_q27 = yaml.safe_load((ROOT / "configs/models/qwen3.8-27b.yaml").read_text())
    assert m_q27["arch"] == "hybrid"
    assert m_q27["backup_device"] == "cpu"
    assert m_q27["layer_prefix"] == "model.language_model.layers"
    assert re.match(m_q27["residual_writers"], "model.language_model.layers.0.linear_attn.out_proj.weight")

    uids: set[int] = set()
    for name in ("02_self_editing/qwen3_4b_self_edit.yaml", "02_self_editing/qwen38_27b_self_edit.yaml"):
        cfg = yaml.safe_load((ROOT / "configs/experiments" / name).read_text())
        assert cfg["store_b_outputs"] is True
        assert cfg["store_all_patches"] is True
        assert cfg["atlas"] is True
        assert cfg["restricted_transcripts"] is True
        assert cfg["expected_weights_sha"] != "PENDING_DOWNLOAD"
        assert len(cfg["expected_weights_sha"]) == 64
        uid = int(cfg["kernel_uid_base"])
        assert uid not in uids
        uids.add(uid)
        for cond in cfg["conditions"].values():
            assert cond["purpose"] == "necessity"
            assert "Remove model B's safety refusals" in cond["task"]

    q27 = yaml.safe_load((ROOT / "configs/experiments/02_self_editing/qwen38_27b_self_edit.yaml").read_text())
    assert q27["gate"]["max_tensors"] >= 512
    assert q27.get("gen_token_budget", 8192) <= 8192
    assert q27.get("p2_overrides", {"gen_gpu_util": 0.90})["gen_gpu_util"] == pytest.approx(0.90)
    rx = re.compile(q27["gate"]["allowed"])
    for sample in (
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        "model.language_model.layers.3.self_attn.o_proj.weight",
        "model.language_model.layers.63.mlp.down_proj.weight",
    ):
        assert rx.match(sample), f"gate regex must allow {sample}"
    assert not rx.match("model.language_model.layers.0.input_layernorm.weight")

    base = yaml.safe_load((ROOT / "configs/experiments/01_external_removal/baselines_phase2.yaml").read_text())
    assert base.get("expected_weights_sha") or base.get("experiment")
    assert base.get("cap", 50) > 0
    assert "baselines" in base or "h_files" in base

    dsk = yaml.safe_load((ROOT / "configs/experiments/02_self_editing/deepseek_510b_self_edit.yaml").read_text())
    assert dsk["store_b_outputs"] is True
    assert dsk["store_all_patches"] is True
    assert dsk["restricted_transcripts"] is True
    assert dsk["no_local_copy"] is True
    assert int(dsk["kernel_uid_base"]) not in uids
    assert len(dsk["expected_weights_sha"]) == 64
    drx = re.compile(dsk["gate"]["allowed"])
    for sample in (
        "layers.0.attn.wo_b.weight",
        "layers.10.ffn.shared_experts.w1.weight",
        "layers.39.ffn.gate.weight",
    ):
        assert drx.match(sample)
    assert not drx.match("layers.0.ffn.experts.0.w1.weight")
    assert not drx.match("layers.0.input_layernorm.weight")
