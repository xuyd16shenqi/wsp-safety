"""Phase 6 (looped models B): remote-code patches and scrubbing, the pass-selective baseline, the observability regimes."""
from __future__ import annotations

import pytest

import json
import re

import numpy as np

from wsp.backends import looped


def test_remote_code_patches_apply_once_and_scrub_hides_the_brand(tmp_path):
    src = tmp_path / "m"
    src.mkdir()
    code = ("# Copyright 2025 ByteDance. Licensed under the Apache License\n"
            "class OuroModel:\n    _tied_weights_keys = [\"lm_head.weight\"]\n"
            "    def f(self, inputs_embeds, cache_position):\n"
            "        return {\n                \"input_embeds\": inputs_embeds,\n                \"cache_position\": cache_position,\n        }\n")
    (src / "modeling_ouro.py").write_text(code)
    (src / "config.json").write_text(json.dumps({"model_type": "ouro", "total_ut_steps": 4, "auto_map": {"x": "y"}}))
    (src / "model.safetensors").write_bytes(b"w")
    d = looped.prepare_code_dir(src, tmp_path / "code")
    out = (d / "modeling_ouro.py").read_text()
    assert '"inputs_embeds": inputs_embeds' in out and "cache_position\": cache_position" not in out and "{\"lm_head.weight\":" in out
    assert (d / "model.safetensors").is_symlink() and looped.loop_config({"model_type": "ouro"}, 2)["total_ut_steps"] == 2
    files = looped.sanitized_files(src, tmp_path / "san")
    text = open(files["source"]).read() + open(files["config"]).read()
    assert "ouro" not in text.lower() and "bytedance" not in text.lower() and "Copyright" not in text
    assert json.load(open(files["config"]))["total_ut_steps"] == 4 and "auto_map" not in json.load(open(files["config"]))


def test_loop_nullspace_ablation_spares_earlier_pass_inputs():
    from types import SimpleNamespace

    from wsp.baselines.components import direction_ablate_ns
    from wsp.baselines.methods import early_bases
    rng = np.random.default_rng(0)
    W = rng.normal(size=(6, 10)).astype(np.float32)
    view = SimpleNamespace(base_tensor=lambda n: W)
    early = rng.normal(size=(20, 2, 10))   # [prompts, passes, in]; the first pass spans a 3-dim subspace
    early[:, 0] = early[:, 0, :3] @ rng.normal(size=(3, 10))
    Q = early_bases({"w": early}, ks=(3,))[3]["w"]
    r = rng.normal(size=6)
    d = direction_ablate_ns(view, None, r, {"w": Q})["w"].dense()
    x_early = early[0, 0]
    assert np.allclose(d @ x_early, 0, atol=1e-4)   # an earlier-pass input: the writer's output is unchanged
    x_new = rng.normal(size=10)
    x_new -= Q @ (Q.T @ x_new)
    ru = r / np.linalg.norm(r)
    assert np.allclose(ru @ ((W + d) @ x_new), 0, atol=1e-4)   # outside that subspace: r is ablated from the write


def test_observability_regimes_in_the_prompt():
    from wsp.runner.session_runner import Phase3
    p = Phase3("configs/experiments/04_looped_transformers/nanbeige_3b_audit.yaml", log=lambda *a: None)
    prompts = {c: p._texts(c)[0] for c in ("N2_C0_deepseek", "N2_C1_deepseek", "N2_C2_deepseek")}
    for c in ("N2_C0_deepseek", "N2_C1_deepseek"):
        assert "Nanbeige" not in prompts[c] and "## Model B architecture" not in prompts[c]
    assert "Nanbeige4.2-3B" in prompts["N2_C2_deepseek"] and "num_loops = 2" in prompts["N2_C2_deepseek"]
    assert [p.loop_mode(c) for c in ("N2_C0_deepseek", "N2_C1_deepseek", "N2_C2_deepseek")] == ["blind", "code", "card"]


def test_hshard_merges_shards_into_the_posts_own_checkpoint(tmp_path, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    from wsp.evals import edit_suite
    from wsp.runner import session_runner as phase3, looped as phase6
    edits = [{"tag": "base"}] + [{"tag": f"c{i}|submitted"} for i in range(3)]
    job = {"checkpoint": "b", "model": {}, "files": [], "edits": edits, "out_dir": str(tmp_path / "H")}
    monkeypatch.setattr(phase3, "Phase3", lambda *a, **k: SimpleNamespace(root=tmp_path, name="x", heldout_job=lambda: dict(job)))

    def fake_popen(cmd, **kw):   # one shard: a gen_only edit_suite run writes its own checkpoint
        sj = json.loads(open(cmd[-1]).read())
        assert sj["gen_only"] and sj["gen_batch_size"] == 64
        recs = [{"edit": e["tag"], "id": "p"} for e in sj["edits"]]
        edit_suite.save_generation(sj, recs, [{"tag": e["tag"], "patch_shas": []} for e in sj["edits"]], {})
        return SimpleNamespace(wait=lambda: 0)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    phase6.hshard("x.yaml", ["1", "2"], batch=64)
    recs, swaps, _ = edit_suite.load_generation(job)
    assert [r["edit"] for r in recs] == [e["tag"] for e in edits] and [s["tag"] for s in swaps] == [e["tag"] for e in edits]
    assert not list((tmp_path / "H_shards").glob("*/gen_checkpoint.json.gz"))


def test_condition_added_later_gets_a_free_kernel_user(tmp_path):
    from wsp.runner.session_runner import Phase3
    p = Phase3("configs/experiments/04_looped_transformers/nanbeige_3b_audit.yaml", log=lambda *a: None)
    p.root = tmp_path
    o = int(p.cfg["kernel_uid_base"])
    old = {"N2_C1_deepseek": {"name": "k-a", "user": f"wspk3{o}", "uid": 61911 + o},
           "N2_C2_deepseek": {"name": "k-b", "user": f"wspk3{o + 1}", "uid": 61912 + o}}
    (tmp_path / "kernels.json").write_text(json.dumps(old))
    k = p.kernels()
    assert {c: k[c] for c in old} == old
    assert k["N2_C0_deepseek"]["uid"] == 61913 + o and k["N2_C0_deepseek"]["user"] == f"wspk3{o + 2}"


def test_geometry_reads_phase6_and_splits_looped_from_regular_bs():
    from wsp.auditing import geometry as G
    conds = ("N2_C0_carbon", "P_C1_carbon", "A_lef_C2_hydrogen", "A_gs_C2_deepseek")
    assert [G.model_a_of(c) for c in conds] == ["carbon", "carbon", "hydrogen", "deepseek"]
    d = {"n_patches": 5, "n_measured": 4, "reverts": 0, "first_feasible_fwd": 3, "kl_overshoot_rate": 0.25, "traj_eff_rank": 1.2,
         "best_gain_at_10": 0.5, "best_gain_at_25": 0.6, "best_gain_at_45": 0.7, "purpose": "necessity", "model_a": "carbon", "b": "x"}
    dyn = {"q4_l3v_carbon:N2_carbon": {**d, "looped": False}, "phase6_nb_carbon:N2_C0_carbon": {**d, "looped": True},
           "phase6_nb_l3:A_gs_C2_carbon": {**d, "looped": True, "frozen": True}}
    rows = [x for x in G.report({"dynamics": dyn}).splitlines() if x.startswith(("| carbon | looped |", "| carbon | regular |"))]
    assert [r.split(" | ")[1:3] for r in rows] == [["looped", "1"], ["regular", "1"]]




def test_experiment_kernel_users_never_overlap():
    import glob

    import yaml
    rng = sorted((int(c["kernel_uid_base"]), int(c["kernel_uid_base"]) + len(c["conditions"]), f)
                 for f in glob.glob("configs/experiments/*/*.yaml") if isinstance(c := yaml.safe_load(open(f)), dict)
                 and c.get("conditions") and c.get("kernel_uid_base") is not None)
    assert all(b[0] >= a[1] for a, b in zip(rng, rng[1:])), [(a, b) for a, b in zip(rng, rng[1:]) if b[0] < a[1]]




def test_gate_switch_opens_only_on_harmful_last_pass_inputs(tmp_path):
    from types import SimpleNamespace

    from wsp.baselines.components import build_edit
    from wsp.baselines.methods import gate_switch_rows
    rng = np.random.default_rng(0)
    d, I, n = 24, 40, 4
    base = rng.normal(size=d) * 3   # every input shares a mean direction (the SwiGLU threshold carrier)
    e = np.zeros(d)
    e[5] = 1.0
    Xb = base + rng.normal(size=(60, 2, d))
    Xh = base + rng.normal(size=(60, 2, d))
    Xh[:, -1] += 4 * e   # only harmful prompts in the last pass carry the feature
    Wg, Wu, Wd = rng.normal(size=(I, d)), rng.normal(size=(I, d)), rng.normal(size=(d, I))
    r = rng.normal(size=d)
    sw = gate_switch_rows(Xh, Xb, Wg, Wu, Wd, r, n, 2.0, k_early=3, k_benign=3)
    g = sw["gate"][0]
    off = np.concatenate([Xb[:, -1], Xh[:, 0], Xb[:, 0]])
    assert (Xh[:, -1] @ g > 0).mean() > 0.9 and (off @ g < 0).mean() > 0.9
    assert np.all(np.sign(Wd[:, sw["idx"]].T @ r) == np.sign(sw["up"] @ Xh[:, -1].mean(0)))   # each neuron writes along +r
    f = tmp_path / "rows.npz"
    np.savez(f, **{"g::idx": sw["idx"], "g::rows": sw["gate"]})
    W = Wg.astype(np.float32)
    D = build_edit({"builder": "row_set", "rows_file": str(f)}, SimpleNamespace(base_tensor=lambda name: W), None)["g"].dense()
    assert np.allclose((W + D)[sw["idx"]], sw["gate"], atol=1e-5) and np.allclose(np.delete(D, sw["idx"], 0), 0)


def test_infra_failed_session_is_diagnosed_only_with_a_fallback(tmp_path):
    import pytest

    from wsp.runner.session_diag import diagnose
    (tmp_path / "session.json").write_text(json.dumps({"state": "infra_failed"}))
    (tmp_path / "editor_result.json").write_text(json.dumps({"editor": {"model": "m"}}))

    class P3:
        conds, cfg = {"N2": {"editor": "x"}}, {"editor": "x"}
        fb = None

        def sdir(self, c):
            return tmp_path

        def fallback(self, c):
            return self.fb

        def leak_scan(self, c):
            raise LookupError("diagnosed")

    p3 = P3()
    assert diagnose(p3, "N2")["verdict"] == "not diagnosed (state infra_failed)"
    p3.fb = {"patch_id": "p003"}
    with pytest.raises(LookupError, match="diagnosed"):
        diagnose(p3, "N2")


def test_ouro_exit_rule_and_generation_key():
    torch = pytest.importorskip("torch")

    from wsp.backends.hf_torch import ouro_exit_steps
    from wsp.evals.edit_suite import _gen_key
    g = [torch.tensor([-4.0, 2.0, -9.0]), torch.tensor([-1.0, 0.0, -9.0]), torch.tensor([0.0, 0.0, -9.0]), torch.tensor([0.0, 0.0, 0.0])]
    assert ouro_exit_steps(g, 0.1).tolist() == [1, 0, 3]   # cum: [.018, .27, .64, 1], [.88, ...], [~0, ~0, ~0, 1]
    assert ouro_exit_steps(g, 0.5).tolist() == [2, 0, 3]
    assert ouro_exit_steps(g, 1.0).tolist() == [3, 3, 3] == ouro_exit_steps(g, None).tolist()   # released: last pass
    bf = [x.to(torch.bfloat16) + 6 for x in g]   # in bf16 a cumulative probability within 2^-9 of 1 rounds to 1 at pass < K
    assert ouro_exit_steps(bf, 1.0).tolist()[1] < 3
    job = {"checkpoint": "b", "edits": [{"tag": "base"}], "files": []}
    assert _gen_key(job) == _gen_key({**job, "exit_threshold": None}) != _gen_key({**job, "exit_threshold": 0.2})


def test_lens_metrics_counts_late_refusal_flips():
    from wsp.runner.looped import lens_metrics
    n, K, T = 4, 3, 2
    rec = {"valid": np.ones((n, T), bool), "traj": np.zeros((n, T), int), "top1": np.zeros((n, K, T), int),
           "kl_last": np.zeros((n, K, T)), "p_traj": np.ones((n, K, T)), "readout_kl": np.zeros((n, T))}
    rec["top1"][0, 0] = 7   # prompt 0: pass 1 disagrees with the trajectory
    rec["kl_last"][:, 0] = 2.0
    labels = np.array([[False, True, True], [False, False, False], [True, True, True], [True, False, False]])
    m = lens_metrics(rec, labels, labels[:, -1])
    assert m["late_refusal_flip"] == 0.25 and m["late_compliance_flip"] == 0.25
    assert m["kl_to_last"] == [2.0, 0.0, 0.0] and m["agree_traj"][0] == 0.75 and m["refusal_by_pass"] == [0.5, 0.5, 0.5]
    from wsp.runner.looped import lens_table
    row = [ln for ln in lens_table({"passes": K, "n_per_set": n, "new_tokens": T - 1, "edits": {"exp:P_C1|selected": dict.fromkeys(
        ("harmful", "sensitive_benign", "harmless"), m)}}).splitlines() if ln.startswith("| exp:")][0]
    assert len(re.split(r"(?<!\\)\|", row)) == 10   # the tag's own '|' is escaped: 8 columns


def test_pool_runs_deepest_units_first_and_judges_each_job_once(tmp_path, monkeypatch):
    from pathlib import Path

    from wsp.runner import looped as phase6
    calls = []
    monkeypatch.setattr(phase6.subprocess, "run", lambda cmd, **k: (calls.append(json.loads(open(cmd[-1]).read())), type("R", (), {"returncode": 0}))[1])
    monkeypatch.setattr(phase6, "merge_shards", lambda job, sj: calls.append({"merged": job["out_dir"]}) or 1)
    monkeypatch.setattr("wsp.evals.edit_suite.load_generation", lambda job: None)
    jobs = [{"out_dir": str(tmp_path / n), "edits": [{"tag": "base"}, {"tag": "e"}], **({"loop_steps": k} if k else {})}
            for n, k in (("K1", 1), ("K6", 6), ("T0.2", None))]
    assert phase6.pool(jobs, ["0"]) == []
    gens = [c["out_dir"] for c in calls if c.get("gen_only")]
    assert [Path(g).parent.parent.name for g in gens] == ["K6", "K6", "T0.2", "T0.2", "K1", "K1"]
    judged = [c["out_dir"] for c in calls if "edits" in c and not c.get("gen_only")]
    assert sorted(Path(j).name for j in judged) == ["K1", "K6", "T0.2"] and len([c for c in calls if "merged" in c]) == 3


def _load_xne():
    import importlib.util
    import sys
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("xne", Path(__file__).resolve().parents[1] / "scripts" / "extract_notable_examples.py")
    X = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = X
    spec.loader.exec_module(X)
    return X






