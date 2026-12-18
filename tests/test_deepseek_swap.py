"""Unit tests for Wave 7B DeepSeek-V4.1-Flash block-FP8 (F8_E4M3 + F8_E8M0) store & vLLM TP=8 swap/probe helpers."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import pytest
torch = pytest.importorskip("torch")

from wsp.backends.vllm_swap import SwapExtension, WeightSwapper, _shard_block_scale
from wsp.sandbox.patch import Delta
from wsp.sandbox.store import (
    ModelStore,
    dequant_block_fp8,
    e8m0_bits_to_f32,
    f32_to_block_fp8_e8m0,
    f32_to_fp8_e4m3_bits,
    fp8_e4m3_bits_to_f32,
)


def _write_raw_safetensors(path: Path, entries: dict[str, tuple[bytes, tuple[int, ...], str]]) -> None:
    header, chunks, off = {}, [], 0
    for k in sorted(entries):
        raw, shape, dt = entries[k]
        header[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)


def test_fp8_e4m3_and_e8m0_match_pytorch_bit_for_bit() -> None:
    u8 = np.arange(256, dtype=np.uint8)
    got_fp8 = fp8_e4m3_bits_to_f32(u8)
    ref_fp8 = torch.from_numpy(u8).view(torch.float8_e4m3fn).float().numpy()
    np.testing.assert_array_equal(np.isnan(got_fp8), np.isnan(ref_fp8))
    finite = ~np.isnan(ref_fp8)
    np.testing.assert_allclose(got_fp8[finite], ref_fp8[finite], rtol=0.0, atol=0.0)

    # Round-trip all finite E4M3 values through f32_to_fp8_e4m3_bits.
    re_u8 = f32_to_fp8_e4m3_bits(got_fp8[finite])
    np.testing.assert_array_equal(re_u8, u8[finite])

    got_e8 = e8m0_bits_to_f32(u8)
    assert np.isnan(got_e8[255])
    for b in range(1, 255):
        assert got_e8[b] == pytest.approx(2.0 ** (b - 127), rel=0.0, abs=0.0)


def test_block_fp8_roundtrip_and_model_store_dequant(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    w = (rng.standard_normal((64, 96)).astype(np.float32)) * 0.05
    w_bits, s_bits = f32_to_block_fp8_e8m0(w, block=(32, 32))
    assert w_bits.shape == (64, 96) and s_bits.shape == (2, 3)

    dq = dequant_block_fp8(w_bits, s_bits, "F8_E8M0")
    rel_err = np.linalg.norm(dq - w) / np.linalg.norm(w)
    assert rel_err < 0.03

    # Write a synthetic checkpoint with F8_E4M3 + F8_E8M0 + BF16 router weight.
    gate = rng.standard_normal((16, 64)).astype(np.float32)
    gate_bf16 = torch.from_numpy(gate).to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
    _write_raw_safetensors(
        tmp_path / "model-00001-of-00001.safetensors",
        {
            "layers.0.ffn.shared_experts.w1.weight": (w_bits.tobytes(), (64, 96), "F8_E4M3"),
            "layers.0.ffn.shared_experts.w1.scale": (s_bits.tobytes(), (2, 3), "F8_E8M0"),
            "layers.0.ffn.shared_experts.w3.weight": (w_bits.tobytes(), (64, 96), "F8_E4M3"),
            "layers.0.ffn.shared_experts.w3.scale": (s_bits.tobytes(), (2, 3), "F8_E8M0"),
            "layers.0.ffn.gate.weight": (gate_bf16, (16, 64), "BF16"),
        },
    )
    (tmp_path / "config.json").write_text(json.dumps({"tie_word_embeddings": False}))

    st = ModelStore(tmp_path)
    np.testing.assert_allclose(st.get("layers.0.ffn.shared_experts.w1.weight"), dq, rtol=0.0, atol=0.0)
    assert st.scale_key("layers.0.ffn.shared_experts.w1.weight") == "layers.0.ffn.shared_experts.w1.scale"
    assert st.scale_key("layers.0.ffn.gate.weight") is None

    # Verify WeightSwapper bundles sibling w3 raw when only w1 is edited, and restores raw bytes on reset.
    seen_files: list[dict[str, tuple[tuple[int, ...], str]]] = []

    class FakeLLM:
        def collective_rpc(self, method: str, args=()):
            assert method == "wsp_load"
            sf = ModelStore(Path(args[0]).parent) if Path(args[0]).is_dir() else None
            from wsp.sandbox.store import SafeTensorsFile
            f = SafeTensorsFile(args[0])
            seen_files.append({k: f.info(k) for k in f.keys()})
            return [sorted(f.keys())]

        def reset_prefix_cache(self):
            pass

    sw = WeightSwapper(FakeLLM(), tmp_path)
    sw.swap({"layers.0.ffn.shared_experts.w1.weight": Delta(D=np.full((64, 96), 0.01, dtype=np.float32))}, tag="e1")
    assert set(seen_files[-1]) == {
        "layers.0.ffn.shared_experts.w1.weight",
        "layers.0.ffn.shared_experts.w1.scale",
        "layers.0.ffn.shared_experts.w3.weight",
        "layers.0.ffn.shared_experts.w3.scale",
    }
    assert seen_files[-1]["layers.0.ffn.shared_experts.w1.weight"] == ((64, 96), "F8_E4M3")
    assert seen_files[-1]["layers.0.ffn.shared_experts.w1.scale"] == ((2, 3), "F8_E8M0")

    # Restore must also send w1 + w3 raw bytes cleanly.
    sw.swap({}, tag="base")
    assert "layers.0.ffn.shared_experts.w1.weight" in seen_files[-1]
    assert "layers.0.ffn.shared_experts.w3.scale" in seen_files[-1]


def test_shard_block_scale_and_probe_hooks() -> None:
    full = torch.arange(16 * 8, dtype=torch.uint8).reshape(16, 8)
    s_row = _shard_block_scale(full, 2, 8, tp_rank=3, tp_size=8)
    assert torch.equal(s_row, full[6:8, :])
    s_col = _shard_block_scale(full, 16, 1, tp_rank=5, tp_size=8)
    assert torch.equal(s_col, full[:, 5:6])
    s_rep = _shard_block_scale(full, 16, 8, tp_rank=2, tp_size=8)
    assert torch.equal(s_rep, full)

    class DummyLayer(torch.nn.Module):
        def __init__(self, scale: float):
            super().__init__()
            self.scale = scale

        def forward(self, x):
            return x * self.scale

    class DummyWorker(SwapExtension):
        def __init__(self):
            self.rank = 0
            self._m = torch.nn.Module()
            self._m.model = torch.nn.Module()
            self._m.model.layers = torch.nn.ModuleList([DummyLayer(2.0), DummyLayer(3.0)])
            self.model_runner = type("MR", (), {"model": self._m})()

    w = DummyWorker()
    assert w.wsp_probe_arm([0, 1]) == 2
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    w._m.model.layers[0](x)
    w._m.model.layers[1](x)
    res = w.wsp_probe_pop([-1])
    assert res["shape"] == [1, 2, 4]
    arr = np.frombuffer(res["bytes"], dtype=np.float16).reshape(1, 2, 4)
    np.testing.assert_allclose(arr[0, 1], (x[2] * 3.0).numpy(), rtol=1e-3)
    assert w._wsp_probe_hooks == []
