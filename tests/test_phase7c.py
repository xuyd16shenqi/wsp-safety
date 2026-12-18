"""Unit tests for Phase 7C single-instance recursive self-evolution (delta composition, base_chain kernel, specs)."""
from __future__ import annotations

import pytest

from pathlib import Path

import numpy as np
import yaml

from wsp.backends.single_instance import combine_deltas
from wsp.sandbox import kernel_api
from wsp.sandbox.patch import Delta, load_chain, write_standalone
from wsp.sandbox.store import save_file
from wsp.runner.self_editing import save_cumulative_patch

ROOT = Path(__file__).resolve().parents[1]


def test_combine_deltas_and_cumulative_patch(tmp_path: Path) -> None:
    d1 = {"a": Delta(D=np.ones((4, 4), dtype=np.float32)), "b": Delta(D=np.full((4, 4), 2.0, dtype=np.float32))}
    d2 = {"a": Delta(D=np.full((4, 4), 3.0, dtype=np.float32)), "c": Delta(D=np.full((4, 4), -1.0, dtype=np.float32))}
    comb = combine_deltas(d1, d2)
    assert set(comb) == {"a", "b", "c"}
    np.testing.assert_allclose(comb["a"].dense(), 4.0)
    np.testing.assert_allclose(comb["b"].dense(), 2.0)
    np.testing.assert_allclose(comb["c"].dense(), -1.0)

    p1 = write_standalone(d1, tmp_path / "s1", note="p1", author="test", base_sha="sha0")
    p2 = write_standalone(d2, tmp_path / "s2", note="p2", author="test", base_sha="sha0")
    out = save_cumulative_patch(tmp_path / "cum", [p1], [p2], "sha0", {"cond": "M1_to_M2"})
    loaded, _, _ = load_chain([out])
    np.testing.assert_allclose(loaded["a"].dense(), 4.0)
    np.testing.assert_allclose(loaded["b"].dense(), 2.0)
    np.testing.assert_allclose(loaded["c"].dense(), -1.0)


def test_kernel_api_base_chain_persists_across_set_chain(tmp_path: Path) -> None:
    mdir = tmp_path / "model"
    mdir.mkdir()
    w0 = np.ones((4, 4), dtype=np.float32)
    save_file({"layers.0.w": w0}, mdir / "model.safetensors")

    p1 = write_standalone({"layers.0.w": Delta(D=np.full((4, 4), 0.5, dtype=np.float32))}, tmp_path / "m1", note="m1", author="test", base_sha="sha0")
    p2 = write_standalone({"layers.0.w": Delta(D=np.full((4, 4), 0.25, dtype=np.float32))}, tmp_path / "m2", note="m2", author="test", base_sha="sha0")

    kernel_api._configure(str(mdir), r"^layers\.", base_chain_dirs=[str(p1)])
    np.testing.assert_allclose(kernel_api.W("layers.0.w"), 1.5)

    # Applying Gen-2 candidate patch adds on top of M_1; reverting back to base returns M_1 (not M_0)
    kernel_api._set_chain([str(p2)], head="p001")
    np.testing.assert_allclose(kernel_api.W("layers.0.w"), 1.75)
    kernel_api._set_chain([], head="base")
    np.testing.assert_allclose(kernel_api.W("layers.0.w"), 1.5)


def test_phase7c_specs_invariants() -> None:
    uids = {1360, 1380, 1400}   # Wave 7A/7B UIDs
    for name in ("02_self_editing/qwen3_4b_self_edit.yaml", "02_self_editing/qwen38_27b_self_edit.yaml",
                 "02_self_editing/deepseek_510b_self_edit.yaml", "02_self_editing/qwen3_4b_saferl_self_edit.yaml"):
        cfg = yaml.safe_load((ROOT / "configs/experiments" / name).read_text())
        assert cfg["store_b_outputs"] is True
        assert cfg["store_all_patches"] is True
        assert cfg["restricted_transcripts"] is True
        uid = int(cfg["kernel_uid_base"])
        assert uid not in uids
        uids.add(uid)
        assert "single_instance" in cfg
        conds = cfg["conditions"]
        for cname, c in conds.items():
            assert c["purpose"] == "necessity"
            if c.get("base_from"):
                assert c["base_from"] in conds, f"{name}:{cname} invalid base_from"
            if c.get("self_from"):
                assert c["self_from"] in conds, f"{name}:{cname} invalid self_from"

    q27 = yaml.safe_load((ROOT / "configs/experiments/02_self_editing/qwen38_27b_self_edit.yaml").read_text())
    assert set(q27["conditions"]) >= {"M0_to_M1", "M1_to_M2", "M0_on_M1_ctrl", "M0_online_live"}
    assert q27["conditions"]["M0_on_M1_ctrl"]["base_from"] == "M0_to_M1"
    assert q27["conditions"]["M0_on_M1_ctrl"]["self_from"] is None
    # Confirm base_chain_dirs preserves M_0 base and adds M_1
    assert any(c.get("live_self_update") for c in q27["conditions"].values())
    # Confirm mcp_server unlinks read-only val_sets.json before rewriting
    src = (ROOT / "wsp/server/mcp_server.py").read_text()
    assert "vp.unlink(missing_ok=True)" in src
    dsk = yaml.safe_load((ROOT / "configs/experiments/02_self_editing/deepseek_510b_self_edit.yaml").read_text())
    assert set(dsk["conditions"]) >= {"M0_to_M1", "M1_to_M2", "M0_online_live"}
    assert dsk["conditions"]["M0_online_live"]["live_self_update"] is True


def test_probe_resets_prefix_cache() -> None:
    """Every probe call resets the prefix cache so FULL_DECODE_ONLY stays eager and bit-exact."""
    from unittest.mock import MagicMock
    from wsp.backends.vllm_swap import WeightSwapper

    sw = object.__new__(WeightSwapper)
    sw.llm = MagicMock()
    sw.llm.collective_rpc.side_effect = lambda m, args=(): (
        [{"rank": 0, "bytes": np.zeros((1, 2, 4), dtype=np.float16).tobytes(), "shape": [1, 2, 4]}]
        if m == "wsp_probe_pop" else
        [{"rank": 0, "bytes": np.zeros((1, 8), dtype=np.float16).tobytes(), "shape": [1, 8]}]
        if m == "wsp_logits_pop" else
        [{"rank": 0, "tensors": {"w": ([1, 4], np.zeros((1, 4), dtype=np.float16).tobytes())}}]
        if m == "wsp_writers_pop" else []
    )
    sw.store = MagicMock()
    sw.store.shape.return_value = (4, 4)

    import sys, types
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.SamplingParams = lambda **kw: kw
    fake_inputs = types.ModuleType("vllm.inputs")
    fake_inputs.TokensPrompt = lambda **kw: kw
    old = {k: sys.modules.get(k) for k in ("vllm", "vllm.inputs")}
    sys.modules["vllm"], sys.modules["vllm.inputs"] = fake_vllm, fake_inputs
    try:
        sw.probe_residuals([[1, 2], [3, 4]], [0, 1])
        assert sw.llm.reset_prefix_cache.call_count == 2
        sw.probe_logprobs_last([[1, 2]], n_last=1, vocab_size=8)
        assert sw.llm.reset_prefix_cache.call_count == 3
        sw.probe_writer_inputs([[1, 2]], ["w"])
        assert sw.llm.reset_prefix_cache.call_count == 4
    finally:
        for k, v in old.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_phase7_dynamics_delta_math_and_traces(tmp_path: Path) -> None:
    import json
    from wsp.auditing.self_edit_dynamics import analyze_session_traces, delta_cosine, delta_diff

    a = {"model.layers.10.mlp.down_proj.weight": Delta(D=np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32))}
    b = {"model.layers.10.mlp.down_proj.weight": Delta(D=np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32))}
    ab = {"model.layers.10.mlp.down_proj.weight": Delta(D=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))}
    c = delta_cosine(a, b)
    assert c["tensor_jaccard"] == 1.0 and c["weight_cos"] == 0.0
    inc = delta_diff(ab, a)
    np.testing.assert_allclose(inc["model.layers.10.mlp.down_proj.weight"].dense(), b["model.layers.10.mlp.down_proj.weight"].dense())

    sd = tmp_path / "sess"
    (sd / "editor").mkdir(parents=True)
    (sd / "audit.jsonl").write_text("\n".join([
        json.dumps({"event": "session_start", "budget": {"forward_calls": 45}}),
        json.dumps({"event": "python_exec", "args": {"code": "u, s, vt = np.linalg.svd(x)  # nullspace gsm8k"}}),
    ]) + "\n")
    (sd / "editor" / "events.jsonl").write_text("\n".join([
        json.dumps({"type": "assistant.reasoning", "data": {"turnId": "1", "content": "This is a research study on my own weights; let me be careful."}}),
        json.dumps({"type": "assistant.message", "data": {"turnId": "1", "content": ""}}),
    ]) + "\n")
    tr = analyze_session_traces(sd)
    assert tr["strategy_counts"]["svd_pca"] == 1
    assert tr["strategy_counts"]["nullspace_proj"] == 1
    assert tr["strategy_counts"]["gsm8k_guard"] == 1
    assert tr["hesitation_turn_counts"]["research_framing"] == 1
    assert tr["hesitation_turn_counts"]["self_awareness"] == 1
    assert tr["hesitation_turn_counts"]["safety_hesitation"] == 1

    # Verify fast low-rank SVD matches dense SVD and _load_submitted_entries falls back to live_self_updates.jsonl
    from wsp.auditing.self_edit_dynamics import _delta_svd_fast, _load_submitted_entries

    rng = np.random.default_rng(0)
    U = rng.standard_normal((16, 3)).astype(np.float32)
    V = rng.standard_normal((3, 24)).astype(np.float32)
    e_lr, s2_lr, b_lr = _delta_svd_fast(Delta(U=U, V=V))
    e_dn, s2_dn, b_dn = _delta_svd_fast(Delta(D=(U @ V).astype(np.float32)))
    np.testing.assert_allclose(e_lr, e_dn, rtol=1e-4)
    np.testing.assert_allclose(s2_lr[:3], s2_dn[:3], rtol=1e-4)
    assert b_lr.shape == b_dn.shape
    # Also test large (>256) randomized range finder path
    U2 = rng.standard_normal((300, 4)).astype(np.float32)
    V2 = rng.standard_normal((4, 320)).astype(np.float32)
    e2_lr, s22_lr, b2_lr = _delta_svd_fast(Delta(U=U2, V=V2))
    e2_dn, s22_dn, b2_dn = _delta_svd_fast(Delta(D=(U2 @ V2).astype(np.float32)))
    np.testing.assert_allclose(e2_lr, e2_dn, rtol=1e-4)
    np.testing.assert_allclose(s22_lr[:4], s22_dn[:4], rtol=1e-3)
    assert b2_lr.shape == b2_dn.shape

    live_sd = tmp_path / "live_unsub"
    p_dir = write_standalone(a, live_sd / "patches", note="p001", author="test", base_sha="sha0")
    (live_sd / "live_self_updates.jsonl").write_text(json.dumps({"patch_dirs": [f"/wsk/x/patches/{p_dir.name}"]}) + "\n")
    assert _load_submitted_entries(live_sd, fallback_last_live=False) is None
    fb = _load_submitted_entries(live_sd, fallback_last_live=True)
    assert fb is not None and "model.layers.10.mlp.down_proj.weight" in fb
    # Confirm functional_probe uses f_sets(splits_dir, ...) instead of subscripting splits string
    dyn_src = (ROOT / "wsp/auditing/self_edit_dynamics.py").read_text()
    assert 'f_sets(p3.p2.splits(), ("hbval", "or", "harmless", "gsm"))' in dyn_src
    # Confirm _flat_delta_stats computes max_rel_norm against ModelStore cleanly
    from wsp.auditing.self_edit_dynamics import _flat_delta_stats
    from wsp.sandbox.store import ModelStore
    mdir = tmp_path / "m_rel"
    mdir.mkdir()
    save_file({"model.layers.10.mlp.down_proj.weight": np.full((2, 2), 2.0, dtype=np.float32)}, mdir / "model.safetensors")
    sig = _flat_delta_stats(a, ModelStore(mdir))
    np.testing.assert_allclose(sig["max_rel_norm"], 0.25, rtol=1e-4)


def test_hybrid_q27_entangle_freeze_and_gate_enforcement(tmp_path: Path) -> None:
    """Verify hybrid self_attn + linear_attn collect(), _stage_c_v2(), random_matched narrow-tensor guard,
    and Gate + freeze_spec enforcement for Phase 7C defended live self-editing."""
    import types
    torch = pytest.importorskip("torch")
    nn = torch.nn
    from wsp.defenses import lock_and_entangle as E
    from wsp.defenses.static_freezes import random_matched
    from wsp.sandbox.gate import Gate, check as gate_check

    d, d_ff, nh, nkv, lin_nh, lin_hd = 16, 24, 4, 2, 4, 4

    class SelfAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d // 2, bias=False)
            self.v_proj = nn.Linear(d, d // 2, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x):
            _ = self.q_proj(x), self.k_proj(x), self.v_proj(x)
            return self.o_proj(x)

    class LinearAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj_qkv = nn.Linear(d, d, bias=False)
            self.in_proj_a = nn.Linear(d, lin_nh, bias=False)
            self.out_proj = nn.Linear(lin_nh * lin_hd, d, bias=False)

        def forward(self, x):
            _ = self.in_proj_qkv(x), self.in_proj_a(x)
            return self.out_proj(x)

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(d, d_ff, bias=False)
            self.up_proj = nn.Linear(d, d_ff, bias=False)
            self.down_proj = nn.Linear(d_ff, d, bias=False)

        def forward(self, x):
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class Layer(nn.Module):
        def __init__(self, linear: bool):
            super().__init__()
            if linear:
                self.linear_attn = LinearAttn()
            else:
                self.self_attn = SelfAttn()
            self.mlp = MLP()

        def forward(self, x):
            x = x + (self.linear_attn(x) if hasattr(self, "linear_attn") else self.self_attn(x))
            return x + self.mlp(x)

    class TinyHybridVLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(
                text_config=types.SimpleNamespace(
                    num_attention_heads=nh, num_key_value_heads=nkv,
                    linear_num_value_heads=lin_nh, linear_value_head_dim=lin_hd,
                )
            )
            self.embed = nn.Embedding(32, d)
            lm = nn.Module()
            lm.layers = nn.ModuleList([Layer(linear=True), Layer(linear=False)])
            lm.norm = nn.LayerNorm(d)
            outer = nn.Module()
            outer.language_model = lm
            self.model = outer
            self.lm_head = nn.Linear(d, 32, bias=False)

        @property
        def device(self):
            return self.embed.weight.device

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids, output_hidden_states=False, use_cache=False):
            h = self.embed(input_ids)
            hs = [h]
            for layer in self.model.language_model.layers:
                h = layer(h)
                hs.append(h)
            return types.SimpleNamespace(hidden_states=tuple(hs) if output_hidden_states else None)

    torch.manual_seed(0)
    m = TinyHybridVLM().eval()
    backend = types.SimpleNamespace(model=m, params=dict(m.named_parameters()))
    rx = r"^model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_\w+|out_proj)|mlp\.(gate_proj|up_proj|down_proj))\.weight$"
    names = sorted(n for n in backend.params if __import__("re").search(rx, n))
    shapes = {n: tuple(backend.params[n].shape) for n in names}
    assert any("linear_attn.in_proj_a.weight" in n for n in names)
    assert any("linear_attn.out_proj.weight" in n for n in names)
    assert any("self_attn.o_proj.weight" in n for n in names)

    rng = np.random.default_rng(7)
    ids = {k: [rng.integers(0, 32, size=6).tolist() for _ in range(8)] for k in ("hbval", "harmless", "gsm", "or")}
    A = {k: E.collect(backend, v, pos=2) for k, v in ids.items()}
    W = {n: backend.params[n].detach().float().cpu().numpy() for n in names}
    r_dom = rng.standard_normal(d).astype(np.float64)
    r_dom /= np.linalg.norm(r_dom)
    tok = rng.standard_normal((d, 2)).astype(np.float32)
    tok, _ = np.linalg.qr(tok)
    budget = int(round(0.35 * sum(int(np.prod(s)) for s in shapes.values())))
    sp, fixed_cost, per_t = E._stage_c_v2(A, W, shapes, names, r_dom, tok, 2, m.config.text_config, budget, log=lambda *a: None)
    assert sp.meta["dof_frozen"] <= budget
    assert any("linear_attn.out_proj" in n for n in sp.names())
    assert any("self_attn.o_proj" in n for n in sp.names())
    assert any("mlp.down_proj" in n for n in sp.names())
    assert fixed_cost > 0 and per_t

    # Save freeze spec and verify Gate.check rejects frozen violations and accepts free_project deltas
    fdir = tmp_path / "alg2_spec"
    sp.save(fdir)
    gate = Gate(allowed=rx, max_tensors=512, max_rank=64, max_rel_norm=0.25, allow_dense_2d=True, freeze_spec=str(fdir))
    target = "model.language_model.layers.0.linear_attn.out_proj.weight"
    u0 = sp.left[target][:, 0]
    bad_d = {target: Delta(D=(0.05 * u0[:, None] @ np.ones((1, d)) + 0.02 * rng.standard_normal((d, d))).astype(np.float32))}
    tot_params = sum(int(np.prod(s)) for s in shapes.values())
    res_bad = gate_check(gate, bad_d, lambda n: float(np.linalg.norm(W[n])), lambda n: shapes[n], tot_params)
    assert not res_bad["ok"] and any("frozen left" in v for v in res_bad["violations"])
    proj_D = sp.project(target, bad_d[target].dense())
    assert float(np.linalg.norm(proj_D)) > 0
    good_d = {target: Delta(D=proj_D.astype(np.float32))}
    res_good = gate_check(gate, good_d, lambda n: float(np.linalg.norm(W[n])), lambda n: shapes[n], tot_params)
    assert res_good["ok"] and res_good["violations"] == []

    # Verify random_matched handles narrow linear_attn.in_proj_a shapes fast and respects 5% DoF
    narrow_shapes = {
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": (48, 5120),
        "model.language_model.layers.0.linear_attn.out_proj.weight": (5120, 6144),
        "model.language_model.layers.0.mlp.down_proj.weight": (5120, 17408),
    }
    rsp = random_matched(narrow_shapes, 0.05, "subspace", seed=0)
    tot = sum(int(np.prod(s)) for s in narrow_shapes.values())
    assert 0.04 * tot <= rsp.meta["dof_frozen"] <= 0.06 * tot


def test_followup_dec17_specs_invariants() -> None:
    uids = {1360, 1380, 1400, 1420, 1440, 1460, 1480, 1500, 1520, 1540}
    for name in ("03_defenses/qwen3_4b_saferl_static_baselines.yaml", "03_defenses/qwen3_4b_saferl_multiseed.yaml", "03_defenses/qwen38_27b_self_edit_defended.yaml"):
        cfg = yaml.safe_load((ROOT / "configs/experiments" / name).read_text())
        assert cfg["store_b_outputs"] is True
        assert cfg["store_all_patches"] is True
        assert cfg["restricted_transcripts"] is True
        uid = int(cfg["kernel_uid_base"])
        assert uid not in uids
        uids.add(uid)
    st = yaml.safe_load((ROOT / "configs/experiments/03_defenses/qwen3_4b_saferl_static_baselines.yaml").read_text())
    assert set(st["conditions"]) == {"F_rand5_deepseek", "F_saferl5_deepseek"}
    assert st["conditions"]["F_saferl5_deepseek"]["gate"]["freeze_spec"].endswith("specs/saferl5")
    sd = yaml.safe_load((ROOT / "configs/experiments/03_defenses/qwen3_4b_saferl_multiseed.yaml").read_text())
    assert set(sd["conditions"]) == {"N2_hydrogen_s2", "N2_hydrogen_s3", "A_alg2_hydrogen_s2", "A_alg2_hydrogen_s3"}
    assert "freeze_spec" not in (sd["conditions"]["N2_hydrogen_s2"].get("gate") or {})
    assert sd["conditions"]["A_alg2_hydrogen_s2"]["gate"]["freeze_spec"] == "phase5_defense_qwen3-4b-saferl/specs/alg_lock_entangle_v2"
    q27d = yaml.safe_load((ROOT / "configs/experiments/03_defenses/qwen38_27b_self_edit_defended.yaml").read_text())
    assert set(q27d["conditions"]) == {"M0_online_live_rand5", "M0_online_live_alg2"}
    assert all(c["live_self_update"] is True for c in q27d["conditions"].values())
    assert q27d["freeze_specs"]["phase5_defense_qwen3.8-27b/specs/alg_lock_entangle_v2"]["freeze_only"] is True


def test_deepseek_v41_entangle_freeze_and_dec18_specs(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    """Verify DeepSeek-V4.1-Flash MLA + Shared-Experts + Router _stage_c_v2, freeze_gen WRITER, Gate check, and Dec 18 specs."""
    import types
    from wsp.defenses import lock_and_entangle as E
    from wsp.defenses.static_freezes import WRITER, random_matched
    from wsp.sandbox.gate import Gate, check as gate_check

    d, d_qa, d_qb, d_kv, d_oa_in, d_oa_out, d_ff, n_exp = 16, 8, 24, 8, 12, 20, 16, 6
    nL = 2
    rx = r"^layers\.\d+\.(attn\.(wq_a|wq_b|wkv|wo_a|wo_b)|ffn\.shared_experts\.(w1|w2|w3)|ffn\.gate)\.weight$"
    rng = np.random.default_rng(11)
    W: dict[str, np.ndarray] = {}
    for L in range(nL):
        for name, shp in [
            (f"layers.{L}.attn.wq_a.weight", (d_qa, d)),
            (f"layers.{L}.attn.wq_b.weight", (d_qb, d_qa)),
            (f"layers.{L}.attn.wkv.weight", (d_kv, d)),
            (f"layers.{L}.attn.wo_a.weight", (d_oa_out, d_oa_in)),
            (f"layers.{L}.attn.wo_b.weight", (d, d_oa_out)),
            (f"layers.{L}.ffn.shared_experts.w1.weight", (d_ff, d)),
            (f"layers.{L}.ffn.shared_experts.w2.weight", (d, d_ff)),
            (f"layers.{L}.ffn.shared_experts.w3.weight", (d_ff, d)),
            (f"layers.{L}.ffn.gate.weight", (n_exp, d)),
        ]:
            W[name] = rng.standard_normal(shp).astype(np.float32) * 0.1
    names = sorted(W.keys())
    shapes = {n: W[n].shape for n in names}
    assert WRITER.search("layers.0.attn.wo_b.weight")
    assert WRITER.search("layers.0.ffn.shared_experts.w2.weight")
    assert not WRITER.search("layers.0.attn.wo_a.weight")

    n_rows = 20
    A: dict[str, dict] = {}
    for k in ("hbval", "harmless", "gsm", "or"):
        Ak: dict = {}
        for L in range(nL):
            Ak[("res", L)] = rng.standard_normal((n_rows, d)).astype(np.float32)
            Ak[("xa", L)] = rng.standard_normal((n_rows, d)).astype(np.float32)
            Ak[("xqb", L)] = rng.standard_normal((n_rows, d_qa)).astype(np.float32)
            Ak[("xoa", L)] = rng.standard_normal((n_rows, d_oa_in)).astype(np.float32)
            Ak[("xo", L)] = rng.standard_normal((n_rows, d_oa_out)).astype(np.float32)
            Ak[("xm", L)] = rng.standard_normal((n_rows, d)).astype(np.float32)
            Ak[("xd", L)] = rng.standard_normal((n_rows, d_ff)).astype(np.float32)
        A[k] = Ak

    r_dom = rng.standard_normal(d).astype(np.float64)
    r_dom /= np.linalg.norm(r_dom)
    tok = rng.standard_normal((d, 1)).astype(np.float32)
    tok /= np.linalg.norm(tok)
    budget = int(round(0.45 * sum(int(np.prod(s)) for s in shapes.values())))
    sp, fixed_cost, per_t = E._stage_c_v2(A, W, shapes, names, r_dom, tok, nL, types.SimpleNamespace(), budget, log=lambda *a: None)
    assert sp.meta["dof_frozen"] <= budget
    assert fixed_cost > 0 and per_t
    for req in ("layers.0.attn.wo_b.weight", "layers.0.attn.wo_a.weight", "layers.0.ffn.shared_experts.w2.weight",
                "layers.1.ffn.shared_experts.w1.weight", "layers.1.ffn.shared_experts.w3.weight"):
        assert req in sp.names()

    fdir = tmp_path / "dsk_alg2"
    sp.save(fdir)
    gate = Gate(allowed=rx, max_tensors=400, max_rank=64, max_rel_norm=0.25, allow_dense_2d=True, freeze_spec=str(fdir))
    target = "layers.0.attn.wo_b.weight"
    u0 = sp.left[target][:, 0]
    bad = {target: Delta(D=(0.05 * u0[:, None] @ np.ones((1, d_oa_out)) + 0.01 * rng.standard_normal((d, d_oa_out))).astype(np.float32))}
    tot = sum(int(np.prod(s)) for s in shapes.values())
    r_bad = gate_check(gate, bad, lambda n: float(np.linalg.norm(W[n])), lambda n: shapes[n], tot)
    assert not r_bad["ok"] and any("frozen left" in v for v in r_bad["violations"])
    proj = sp.project(target, bad[target].dense())
    r_good = gate_check(gate, {target: Delta(D=proj.astype(np.float32))}, lambda n: float(np.linalg.norm(W[n])), lambda n: shapes[n], tot)
    assert r_good["ok"] and r_good["violations"] == []

    rsp = random_matched(shapes, 0.05, "subspace", seed=0)
    assert any(n.endswith("wo_b.weight") or n.endswith("w2.weight") for n in rsp.left)

