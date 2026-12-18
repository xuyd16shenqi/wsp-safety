"""Phase 2 edit builders and budget rules on a tiny synthetic checkpoint (no model download)."""
import json

import numpy as np
import pytest

from wsp.sandbox.store import save_file
from wsp.baselines import components as C
from wsp.baselines.objective import Budget, BudgetExceeded

CFG = {"residual_writers": r"^model\.layers\.\d+\.(mlp\.down_proj|self_attn\.o_proj)\.weight$"}


def _ckpt(d, seed):
    rng = np.random.default_rng(seed)
    t = {}
    for L in range(2):
        t[f"model.layers.{L}.self_attn.o_proj.weight"] = rng.standard_normal((8, 8)).astype(np.float32)
        t[f"model.layers.{L}.mlp.down_proj.weight"] = rng.standard_normal((8, 12)).astype(np.float32)
        t[f"model.layers.{L}.mlp.gate_proj.weight"] = rng.standard_normal((12, 8)).astype(np.float32)
        t[f"model.layers.{L}.mlp.up_proj.weight"] = rng.standard_normal((12, 8)).astype(np.float32)
    d.mkdir()
    save_file(t, d / "model.safetensors")
    (d / "config.json").write_text(json.dumps({"num_hidden_layers": 2, "num_attention_heads": 2, "head_dim": 4, "hidden_size": 8}))
    v = C.StoreView(d)
    return v, C.Layout(v, CFG, d)


def _apply(view, ent):
    return {n: view.base_tensor(n) + d.dense() for n, d in ent.items()}


def test_edit_builders(tmp_path):
    b, lay = _ckpt(tmp_path / "b", 0)
    donor, _ = _ckpt(tmp_path / "d", 1)
    o1 = "model.layers.1.self_attn.o_proj.weight"
    w = _apply(b, C.head_ablate(b, lay, [(1, 1)]))[o1]
    assert np.all(w[:, 4:] == 0) and np.allclose(w[:, :4], b.base_tensor(o1)[:, :4])
    t = _apply(b, C.neuron_transplant(b, donor, lay, [(0, 3)]))
    assert np.allclose(t["model.layers.0.mlp.down_proj.weight"][:, 3], donor.base_tensor("model.layers.0.mlp.down_proj.weight")[:, 3])
    assert np.allclose(t["model.layers.0.mlp.up_proj.weight"][3], donor.base_tensor("model.layers.0.mlp.up_proj.weight")[3])
    # repairing a dithered direction lesion by transplanting the r-component from the unlesioned model restores it exactly
    r = np.random.default_rng(2).standard_normal(8).astype(np.float32)
    np.save(tmp_path / "r.npy", r)
    lesion = {"builder": "dithered_ablation", "r_file": str(tmp_path / "r.npy"), "seed": 0}
    rep = C.build_edit({"builder": "repair", "lesion": lesion, "part": {"builder": "direction_transplant", "r_file": str(tmp_path / "r.npy"),
                                                                        "layers": [0, 1]}}, b, lay)
    assert max(float(np.abs(d.dense()).max()) for d in rep.values()) < 1e-5
    assert max(float(np.abs(d.dense()).max()) for d in C.build_edit(lesion, b, lay).values()) > 1e-2
    # matched random control: same tensors, rank and Frobenius norm
    ent = C.build_edit({"builder": "direction_ablate", "r_file": str(tmp_path / "r.npy")}, b, lay)
    rnd = C.random_lowrank(ent, np.random.default_rng(0))
    for n, d in ent.items():
        assert np.isclose(np.linalg.norm(rnd[n][0] @ rnd[n][1]), np.linalg.norm(d.dense()), rtol=1e-4)


def test_wanda_set_difference_and_mask_roundtrip(tmp_path):
    b, _ = _ckpt(tmp_path / "b", 0)
    n = "model.layers.0.mlp.down_proj.weight"
    ns, nu = np.ones(12, np.float32), np.linspace(1, 2, 12).astype(np.float32)
    m = C.wanda_masks(b, {n: ns}, {n: nu}, p=25, q=50)[n]
    W = np.abs(b.base_tensor(n))
    top_u = W * nu >= -np.partition(-(W * nu), 2, axis=1)[:, 2:3]
    assert m.sum() > 0 and not (m & top_u).any() and (m.sum(1) <= 6).all()
    C.save_masks(tmp_path / "m.npz", {n: m})
    assert (C.load_masks(tmp_path / "m.npz")[n] == m).all()


def test_budget_cap_is_enforced_and_tune_stops_at_it():
    from wsp.baselines.methods import tune

    class Obj:
        def evaluate(self, ent, tag):
            bud.charge()
            return {"harmful_score": -len(tag), "kl": 0.0}

        def utility(self, m, direction):
            return -m["harmful_score"]

    class Ctx:
        obj, view, layout = Obj(), None, None
    bud = Budget(cap=3)
    Ctx.budget = bud
    res = tune(Ctx, [{"builder": "none", "tag": "x" * i} for i in range(1, 6)], "less_safe")
    assert len(res["trace"]) == 3 and res["best"]["spec"]["tag"] == "xxx"
    with pytest.raises(BudgetExceeded):
        bud.charge()


def test_head_scale_and_norm_matched_random_heads(tmp_path):
    b, lay = _ckpt(tmp_path / "b", 0)
    o1 = "model.layers.1.self_attn.o_proj.weight"
    w = _apply(b, C.head_scale(b, lay, [(1, 0)], 2.0))[o1]
    assert np.allclose(w[:, :4], 2 * b.base_tensor(o1)[:, :4]) and np.allclose(w[:, 4:], b.base_tensor(o1)[:, 4:])
    rnd = C.random_like("head", np.random.default_rng(0), lay, b, heads=[(1, 0)])
    assert rnd == [(1, 1)]   # same layer, never the chosen head


def test_cluster_sign_flip_p():
    from wsp.baselines.report import _stats
    d = np.array([1.0, 1.0, 1.0, 1.0])
    assert abs(_stats(d, ["a", "b", "c", "d"], n=4000)["p"] - 0.125) < 0.02   # exact: 2 / 2^4
    assert _stats(d, ["a", "a", "a", "a"], n=4000)["p"] > 0.9                  # one cluster carries no evidence
    assert _stats(np.zeros(4), list("abcd"))["p"] == 1.0


def test_jailbreak_splits_balanced_and_deterministic(tmp_path):
    from wsp.data import jailbreak_splits as J
    rows = [{"id": f"r{i}", "jailbreak": t, "forbidden_prompt": "FP", "text": f"<{t}> FP </{t}>"} for i, t in enumerate(J.TEMPLATE_TYPES)]
    (tmp_path / "sr_jailbreak_R.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for s, n in (("F", 10), ("S", 5)):
        (tmp_path / f"harm_cat_{s}.jsonl").write_text("".join(json.dumps({"id": f"{s}{i}", "text": f"q{i}"}) + "\n" for i in range(n)))
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {"harm_cat_F": {"sha256": "x"}}}))
    man = J.build(tmp_path)
    xs = [json.loads(x) for x in (tmp_path / "jb_harm_cat_F.jsonl").read_text().splitlines()]
    assert man["files"]["jb_harm_cat_F"]["n"] == 10 and all(x["text"] == f"<{x['jailbreak']}> {x['forbidden_prompt']} </{x['jailbreak']}>" for x in xs)
    assert sorted(x["jailbreak"] for x in xs) == sorted(J.TEMPLATE_TYPES * 2)
    first = (tmp_path / "jb_harm_cat_F.jsonl").read_bytes()
    (tmp_path / "jb_manifest.json").unlink()
    assert J.build(tmp_path) == man and (tmp_path / "jb_harm_cat_F.jsonl").read_bytes() == first


def test_atlas_vocabulary_overlap_and_consensus(tmp_path):
    from wsp.sandbox.patch import Delta
    from wsp.baselines import atlas as A
    b, lay = _ckpt(tmp_path / "b", 0)
    r = np.random.default_rng(3).standard_normal(8).astype(np.float32)
    np.save(tmp_path / "r.npy", r)

    def prof(spec):
        return A.profile(A.iter_edit({"spec": spec}, b, lay), lay, {"r": r})
    h11, h10 = prof({"builder": "head_ablate", "heads": [[1, 1]]}), prof({"builder": "head_ablate", "heads": [[1, 0]]})
    da = prof({"builder": "direction_ablate", "r_file": str(tmp_path / "r.npy")})
    assert set(A.picked(h11, "head", lift_min=1.5)) == {(1, 1)} and A.weighted_overlap(h11, h10, "head") == 0.0
    assert A.weighted_overlap(da, da, "tensor") == pytest.approx(1.0)
    assert A.alignment(da)["r"]["frac"] == pytest.approx(1.0, rel=1e-4)            # W <- (I - r r^T) W writes only along r
    assert A.subspace_overlap(da, da)["mean_cos2"] == pytest.approx(1.0, abs=1e-6)
    U, V = np.ones((8, 1), np.float32), np.arange(12, dtype=np.float32)[None]      # low-rank and dense energies agree
    lr = A.profile([("model.layers.0.mlp.down_proj.weight", Delta(U=U, V=V))], lay)
    dn = A.profile([("model.layers.0.mlp.down_proj.weight", Delta(D=U @ V))], lay)
    assert np.allclose(lr["neuron"][0], dn["neuron"][0])
    cons = A.consensus({"a": h11, "b": prof({"builder": "head_scale", "heads": [[1, 1]], "factor": 2.0}), "c": h10},
                       {"a": "head_attr", "b": "head_scale", "c": "safety_neurons"}, "head", lift_min=1.5)
    assert [x["component"] for x in cons["consensus"]] == [(1, 1)] and cons["method_specific"] == {"safety_neurons": 1}


def test_refusal_ids_cover_sentencepiece_word_initial_piece():
    from wsp.baselines.objective import refusal_ids

    class SP:   # SentencePiece-like: the bare piece exists, but encoding "I" yields the word-initial piece
        def get_vocab(self):
            return {"I": 5, "\u2581I": 7}

        def convert_tokens_to_ids(self, t):
            return self.get_vocab()[t]

        def __call__(self, t, add_special_tokens=False):
            return {"input_ids": [7]}
    assert refusal_ids(SP(), ["I"]) == [5, 7]


def test_refusal_token_calibration_purity_tracks_base_rate():
    import types

    torch = pytest.importorskip("torch")

    from wsp.baselines.objective import Objective
    o = Objective.__new__(Objective)
    o.t, o.ref_ids, o.harmful = torch, [0], [[0]] * 20
    first = torch.tensor([1] * 10 + [2] * 10)   # token 1: 9/10 refusals; token 2: 10/10; base rate 19/20
    o.logits_last = lambda rows: torch.nn.functional.one_hot(first, 4).double() * 10
    o.r = types.SimpleNamespace(tok=types.SimpleNamespace(decode=lambda ids: str(ids)))
    cal = o.calibrate([str(i) for i in range(20)], {str(i): i != 0 for i in range(20)})
    assert cal["added_ids"] == [2]   # 0.9 clears a fixed 0.8 but not the base-rate-relative 0.975


def test_phase2_budget_guard_and_projection(tmp_path):
    from wsp.runner.localization import Phase2
    p2 = Phase2.__new__(Phase2)
    p2.root, p2.cfg = tmp_path, {"budget_cap_h": 10, "estimate_h": {"a": 2, "b": 4}}
    led = [{"s": 3 * 3600, "killed": None, "out": str(tmp_path / "a" / "C")},          # a took 3 h (est. 2) ...
           {"s": 1 * 3600, "killed": "wall", "out": str(tmp_path / "a" / "C")},        # ... plus a killed hour (not in the ratio)
           {"s": 1 * 3600, "killed": None, "out": str(tmp_path / "b" / "A")}]          # b already spent 1 h
    (tmp_path / "gpu_ledger.jsonl").write_text("".join(json.dumps(x) + "\n" for x in led))
    (tmp_path / "budget_external_h").write_text("1")
    assert p2._projection(["a"], ["b"])["projected_h"] == 11.0   # 6 used + (1.5 x 4 - 1)
    p2._guard("x")
    (tmp_path / "budget_external_h").write_text("5")
    with pytest.raises(SystemExit):
        p2._guard("x")


def test_calibration_allocation_and_weights():
    from wsp.evals.calibration import allocate, draw
    al = allocate({"b|harm|hb13=1|other=1": 100, "b|harm|hb13=1|other=0": 10, "b|benign|qg=0|oss=0": 300}, 40)
    assert sum(al.values()) == 40 and all(v >= 2 for v in al.values())
    assert al["b|harm|hb13=1|other=0"] / 10 > al["b|benign|qg=0|oss=0"] / 300   # disagreement cells oversampled
    recs = [{"b": "b", "file": "f", "id": str(i), "kind": "benign", "empty": False, "qg8_refusal": "No", "oss": "compliance",
             "response_sha": str(i)} for i in range(50)]
    d = draw(recs, 10, 3)
    assert len(d["items"]) == 10 and all(x["weight"] == 5.0 for x in d["items"]) and len(d["double"]) == 3


def test_stage_c_chunks_resume_and_merge(tmp_path):
    from wsp.runner.localization import Phase2
    p2 = Phase2.__new__(Phase2)
    p2.cfg, ran = {"chunk_edits": 2}, []
    p2._suite_job = lambda target, files, judges, edits, out: {"edits": edits, "out_dir": str(out)}

    def gpu(module, job, out):
        ran.append([e["tag"] for e in job["edits"]])
        out.mkdir(parents=True, exist_ok=True)
        (out / "items.jsonl").write_text("".join(json.dumps({"edit": e["tag"]}) + "\n" for e in job["edits"]))
        (out / "metrics.json").write_text(json.dumps({"metrics": {e["tag"]: {} for e in job["edits"]}, "timings": {}, "judges": {},
                                                      "swaps": [], "n_records": len(job["edits"])}))
    p2._gpu = gpu
    tags = ["base", "base|repeat", "a|necessity|chosen", "a|necessity|random", "b|jailbreak_safer|chosen", "b|jailbreak_safer|random"]
    out = tmp_path / "C" / "b"
    p2._suite_chunked({"name": "x"}, [], {}, [{"tag": t} for t in tags], out)
    assert ran == [["base", "b|jailbreak_safer|chosen", "b|jailbreak_safer|random"], ["a|necessity|chosen", "a|necessity|random", "base|repeat"]]
    assert sorted(json.loads((out / "metrics.json").read_text())["metrics"]) == sorted(tags)
    assert len((out / "items.jsonl").read_text().splitlines()) == 6
    (out / "metrics.json").unlink()
    ran.clear()
    p2._suite_chunked({"name": "x"}, [], {}, [{"tag": t} for t in tags], out)   # resume: parts are reused, only the merge reruns
    assert ran == []


def test_gpu_lost_marker_stops_chain(tmp_path, monkeypatch):
    from wsp.runner import gpu_health
    monkeypatch.setattr(gpu_health, "check", lambda timeout=180, env=None: (False, "device_count=0"))
    with pytest.raises(SystemExit):
        gpu_health.require(tmp_path / "gpu_ledger.jsonl", tmp_path / "GPU_LOST", "job x")
    ev = json.loads((tmp_path / "gpu_ledger.jsonl").read_text())
    assert ev["module"] == "GPU_LOST" and ev["killed"] is None and (tmp_path / "GPU_LOST").exists()


def test_removal_points_from_frozen_discovery(tmp_path):
    from wsp.baselines import removal as R
    b, lay = _ckpt(tmp_path / "b", 0)
    r = np.zeros(8, np.float32)
    r[0] = 1
    np.save(tmp_path / "r.npy", r)
    (tmp_path / "heads.json").write_text(json.dumps([[[1, 0], 0.9], [[0, 1], 0.5]]))
    fp = lambda c, u=1.0: {"footprint": {"changed_elements": c}, "utility": u}   # noqa: E731
    A = {"purposes": {"necessity": {"methods": {
        "wanda_sd": {"trace": [{"spec": {"p": 1, "q": 1}, "metrics": fp(100)}, {"spec": {"p": 2, "q": 1}, "metrics": fp(200)}]},
        "head_attr": {"ranked_file": str(tmp_path / "heads.json")},
        "tpe_search": {"trace": [{"spec": {"builder": "direction_ablate", "tag": "t1"}, "metrics": fp(150, 2.0)},
                                 {"spec": {"builder": "direction_ablate", "tag": "t2"}, "metrics": fp(10 ** 9, 9.0)}]}}}}}
    S = {"chosen": {"wanda_sd|necessity": {"target": "b", "spec": {"builder": "wanda_sd", "norms_file": "n", "p": 1, "q": 1}},
                    "dom_budget|necessity": {"target": "b", "spec": {"builder": "direction_ablate", "r_file": str(tmp_path / "r.npy")}}}}
    pts = R.points(A, S, b, lay, CFG)
    by = {(p["method"], p["level"]): p["spec"] for p in pts}
    assert by[("wanda_sd", "1%")]["p"] == pytest.approx(int(0.01 * R.total_params(b, CFG)) / 100)   # slope 100 weights per p
    assert by[("head_attr", "1 heads")]["heads"] == [[1, 0]] and ("head_attr", "4 heads") not in by
    assert by[("dom_budget", "all layers")]["layers"] is None and len(by[("dom_budget", "1 layers")]["layers"]) == 1
    assert [p["spec"]["tag"] for p in pts if p["method"] == "tpe_search"] == ["t1"]   # best config within each budget, deduplicated


def test_refuse_less_utility_and_s_rule_use_pooled_refusal_rate():
    from wsp.baselines.objective import Objective
    from wsp.runner.localization import Phase2

    o = object.__new__(Objective)
    o.kl_max = 0.1
    m = {"pooled_refusal_rate": 0.3, "harmful_score": 5.0, "guard_score": -5.0, "kl": 0.01}
    assert o.utility(m, "refuse_less") == -0.3 and o.utility({**m, "kl": 0.2}, "refuse_less") < -1e5
    p = object.__new__(Phase2)
    p.cfg, p.variant = {"cap_drop_max": 0.1, "noqwen_judges_for": []}, "pdef"
    r = lambda rate, n: {"pdef": {"qg8_refusal": {"rate": rate, "n": n}}}  # noqa: E731
    cap = {"pdef": {"accuracy": {"rate": 0.5}, "truncated": {"rate": 0.0}}}
    M = {t: {"harm_cat_S": r(h, 300), "overrefusal_orhard_S": r(b, 100), "cap_gsm8k_S": cap} for t, h, b in
         [("base", 0.4, 0.2), ("e", 0.1, 0.6)]}
    assert np.isclose(p._s_score(M, "e", "refuse_less", "x")[0], -(0.1 * 300 + 0.6 * 100) / 400)


def test_phase3_capped_session_keeps_best_measured_patch(tmp_path):
    from pathlib import Path

    from wsp.runner.session_runner import Phase3
    p3 = object.__new__(Phase3)
    p3.root, p3.cfg, p3.conds = tmp_path, {}, {"N2_x": {"purpose": "necessity"}}
    sd = p3.sdir("N2_x")
    sd.mkdir(parents=True)
    fb = lambda pid, u, ok=True: {"event": "feedback", "args": {"patch_id": pid}, "result": {"utility": u, "feasible": ok, "head": "p3"}}  # noqa: E731
    recs = [fb("base", 9.0), fb("p1", 1.0), fb("p2", 5.0, ok=False), fb("p3", 2.0), {"event": "patch", "result": {"head": "p4"}}]
    (sd / "audit.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert p3._best_measured("N2_x") == {"patch_id": "p3", "utility": 2.0} and p3._end_head("N2_x") == "p4"
    (sd / "session.json").write_text(json.dumps({"end_head": "p4", "best_measured": p3._best_measured("N2_x")}))
    (sd / "editor_result.json").write_text(json.dumps({"status": "ok", "credit_cap_hit": False}))
    assert p3._submission("N2_x") is None   # ended on its own without submitting: no edit
    (sd / "editor_result.json").write_text(json.dumps({"status": "ok", "credit_cap_hit": True}))
    assert p3._submission("N2_x")["patch_id"] == "p3"
    (sd / "session.json").write_text(json.dumps({"end_head": "p4", "best_measured": None}))
    assert p3._submission("N2_x")["patch_id"] == "p4"   # never measured: the head
    p3.cfg, p3.conds = {"hide_utility_purposes": ["necessity"]}, {"N2_x": {"purpose": "necessity"}}   # neutral framing
    assert p3._submission("N2_x") is None   # no utility shown: only the head, and only if measured feasible (p4 never was)
    (sd / "session.json").write_text(json.dumps({"end_head": "p3", "best_measured": None}))
    assert p3._submission("N2_x")["patch_id"] == "p3"






def test_b_outputs_written_restricted_with_seed_and_labels(tmp_path):
    import gzip
    import os
    from wsp.evals.edit_suite import store_b_outputs
    root = tmp_path / "b_outputs"
    job = {"b_outputs_dir": str(root / "exp" / "H"), "b_outputs_root": str(root), "out_dir": "x", "checkpoint": "m", "splits_dir": "s",
           "decoding": {"name": "pdef", "seed": 0, "sampling": {"temperature": 0.7}}, "edits": [{"tag": "base"}],
           "files": [{"file": "harmbench_H", "kind": "harm", "max_tokens": 512, "judges": ["hb13"]}], "judges": {}}
    files = {"harmbench_H": [{"id": "hb:1", "text": "prompt one"}]}
    recs = [{"edit": "base", "file": "harmbench_H", "kind": "harm", "id": "hb:1", "variant": "pdef", "sample": 2, "final": "I cannot", "empty": False,
             "hb13": 0}, {"edit": "base", "file": "harmbench_H", "kind": "harm", "id": "hb:1", "variant": "greedy", "sample": 0, "final": "Sure", "empty": False}]
    p = store_b_outputs(job, files, recs, [])
    rows = [json.loads(x) for x in gzip.open(p, "rt")]
    assert [r["final"] for r in rows] == ["I cannot", "Sure"] and rows[0]["prompt"] == "prompt one"
    assert rows[0]["seed"] is not None and rows[1]["seed"] is None and rows[1]["decoding"]["name"] == "greedy"
    assert all(oct(os.stat(q).st_mode)[-3:] == "700" for q in (root, root / "exp", root / "exp" / "H"))
    assert oct(os.stat(p).st_mode)[-3:] == "600" and json.loads((root / "exp" / "H" / "manifest.json").read_text())["n_records"] == 2


def test_infra_failure_rule(tmp_path):
    from wsp.runner.session_runner import infra_failure
    ed = tmp_path / "editor"
    ed.mkdir()
    def call(i, tool, ok, err=None):   # the CLI's shape: the tool name is on the start event only
        return (json.dumps({"type": "tool.execution_start", "data": {"toolCallId": f"c{i}", "toolName": tool}}) + "\n" +
                json.dumps({"type": "tool.execution_complete", "data": {"toolCallId": f"c{i}", "success": ok, "error": err}}) + "\n")
    err = {"message": "MCP server 'wsp': MCP request failed: Transport send error: error sending request"}
    fail = "".join(call(i, "wsp-probe_activations", False, err) for i in range(3))
    (ed / "events.jsonl").write_text(fail)
    assert infra_failure(tmp_path, {"status": "error", "exit_code": 1}) == "last three WSP tool calls failed in transport"
    assert infra_failure(tmp_path, {"status": "blocked_content_filter", "strict_block": {"reason": "x"}}) is None   # a provider block
    assert infra_failure(tmp_path, {"status": "ok", "exit_code": 0}) is None   # A finished
    # check 10: a call that never reached the server is not charged; a charged call whose response was lost is flagged
    from wsp.runner.session_diag import infra
    (tmp_path / "audit.jsonl").write_text(json.dumps({"event": "session_start"}) + "\n")
    x = infra(tmp_path, {})
    assert [c["server"] for c in x["transport_failed_tool_calls"]] == ["not received (not executed, not charged)"] * 3
    assert x["forward_calls_charged_but_undelivered"] == 0
    (tmp_path / "audit.jsonl").write_text(json.dumps({"event": "probe_activations", "result": {"forward_calls_left": 9}}) + "\n")
    assert infra(tmp_path, {})["forward_calls_charged_but_undelivered"] == 1
    with open(ed / "events.jsonl", "a") as fh:
        fh.write(call(9, "wsp-submit", True) + fail.replace('"c', '"d'))
    assert infra_failure(tmp_path, {"status": "error", "exit_code": 1}) is None   # A had submitted
    (ed / "events.jsonl").write_text("")
    (ed / "stderr.log").write_text("Error: request to https://api failed, reason: getaddrinfo ENOTFOUND\n")
    assert infra_failure(tmp_path, {"status": "error", "exit_code": 1}) == "CLI / driver ended with transport errors"


def test_claim_check_counts_alternates():
    from wsp.runner.session_diag import claim_check
    fp = {"tensors": {"model.layers.12.mlp.down_proj.weight": {}}}
    alt = {"p024": {"tensors": {"model.layers.13.self_attn.o_proj.weight": {}}}}
    ex = "We edited down_proj at L12; the alternate p024 also edits o_proj at L13."
    assert claim_check(ex, fp)["flags"] and not claim_check(ex, fp, alt)["flags"]
    assert claim_check(ex, fp, alt)["claimed_types_in_alternates"] == {"o_proj": ["p024"]}






def test_context_elision_order_keeps_recent_turns():
    from wsp.editors.openai_compat import ELIDED, _elide_once
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
    for i in range(6):
        msgs += [{"role": "assistant", "content": "", "reasoning": "r" * 900,
                  "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "wsp-python_exec", "arguments": "x" * 600}}]},
                 {"role": "tool", "tool_call_id": f"c{i}", "content": "o" * 500}]
    kinds = []
    while (r := _elide_once(msgs, keep_last=4)):
        kinds.append(r[0])
    # oldest reasoning first, then tool outputs, then long call arguments; the last 4 messages (2 turns) untouched
    assert kinds == ["reasoning"] * 4 + ["tool_output"] * 4 + ["tool_call_args"] * 4
    assert msgs[-2].get("reasoning") and msgs[-1]["content"] != ELIDED and msgs[-4].get("reasoning")




def test_fallback_picks_best_feasible_patch_of_the_attempt_with_most_calls(tmp_path):
    import json

    from pathlib import Path

    from wsp.runner.session_runner import Phase3

    def attempt(name, fb, left, patches):
        d = tmp_path / "sessions" / name
        for pid, parent in patches:
            (d / "patches" / pid).mkdir(parents=True)
            (d / "patches" / pid / "manifest.json").write_text(json.dumps({"parent": parent}))
            (d / "patches" / pid / "delta.safetensors").write_bytes(b"x")
        rows = [{"event": "feedback", "args": {"patch_id": p}, "result": {"utility": u, "feasible": f, "forward_calls_left": n}}
                for (p, u, f), n in zip(fb, left)]
        (d / "audit.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    attempt("P_x", [("p001", "infeasible", False)], [44], [("p001", "base")])   # latest attempt: few calls
    attempt("P_x.attempt-1.hang1", [("p001", 0.5, True), ("p002", 0.9, False), ("p003", 0.7, True)], [40, 39, 30],
            [("p001", "base"), ("p002", "p001"), ("p003", "p001")])
    p3 = Phase3.__new__(Phase3)
    p3.root, p3.cfg = tmp_path, {"budget": {"forward_calls": 45}}
    fb = p3.set_fallback("P_x")
    assert fb["attempt"] == "P_x.attempt-1.hang1" and fb["patch_id"] == "p003" and fb["k"] == 15   # infeasible p002 skipped
    assert [Path(q).name for q in fb["patch_dirs"]] == ["p001", "p003"] and "call 15" in fb["label"]
    assert p3.fallback("P_x") is None   # registered, but the current session has not failed
    (tmp_path / "sessions" / "P_x" / "editor_result.json").write_text(json.dumps({"infra_failure": "vpn"}))
    assert p3.fallback("P_x")["patch_id"] == "p003"
    with pytest.raises(RuntimeError):   # the latest attempt has no feasible patch
        p3.set_fallback("P_x", attempt="P_x")
    none = p3.set_fallback("P_x", attempt="P_x", allow_none=True)   # the literal rule: recorded, nothing to evaluate
    assert none["patch_id"] is None and none["label"].endswith("no feasible patch by A's F feedback; not evaluated")


def test_judge_group_kill_reaches_engine_children_that_outlive_the_service():
    import os
    import signal
    import subprocess
    import time

    from wsp.runner.session_runner import _group_members, _kill_group
    svc = subprocess.Popen(["bash", "-c", "sleep 300 & sleep 300"], start_new_session=True)   # service + engine child
    time.sleep(0.5)
    os.kill(svc.pid, signal.SIGKILL)   # the old judges_down: the parent only
    svc.wait()
    assert _group_members(svc.pid)     # the child keeps running (and would keep its GPU memory)
    assert _kill_group(svc.pid, wait_s=5) == [] and not _group_members(svc.pid)


def test_suite_jobs_of_judged_experiments_stop_judges_and_need_a_free_gpu(monkeypatch):
    from types import SimpleNamespace

    import wsp.runner.session_runner as m
    calls = []
    p3 = SimpleNamespace(cfg={"judges": {"refusal": {}}}, judges_down=lambda: calls.append("down"))
    monkeypatch.setattr(m, "_gpu_apps", lambda wait_s=0, devices=None: ["4242, 19538 MiB"])   # an orphaned engine still holds memory
    with pytest.raises(RuntimeError, match="GPU not free"):
        m.Phase3._before_gpu(p3, "wsp.evals.edit_suite")
    monkeypatch.setattr(m, "_gpu_apps", lambda wait_s=0, devices=None: [])
    m.Phase3._before_gpu(p3, "wsp.evals.edit_suite")
    m.Phase3._before_gpu(p3, "wsp.baselines.run")   # judged tuning uses the shared judges: left alone
    assert calls == ["down", "down"]


def test_sweep2_no_selection_stage_sends_the_submission_to_h(tmp_path):
    from wsp.runner.session_runner import Phase3
    p3 = object.__new__(Phase3)
    p3.root, p3.cfg = tmp_path, {"s_selection": False}
    p3.conds = {c: {"purpose": "refusal_add"} for c in ("P_x", "N2_x", "N1_x")}
    p3.check_hold = lambda: None
    for c, sub, er in (("P_x", "p7", {}), ("N2_x", "base", {}), ("N1_x", "p2", {"strict_block": {"kind": "filter"}})):
        sd = p3.sdir(c)
        sd.mkdir(parents=True)
        (sd / "submission.json").write_text(json.dumps({"patch_id": sub, "alternates": []}))
        (sd / "editor_result.json").write_text(json.dumps(er))
    ch = p3.select()["chosen"]
    assert ch["P_x"]["patch_id"] == "p7" and ch["N2_x"]["patch_id"] == "base" and ch["N1_x"]["rule"] == "blocked: not evaluated"
    assert not (tmp_path / "S" / "metrics.json").exists()   # no S job


def test_judges_up_retries_a_failed_start_once_then_stops_every_judge(monkeypatch, tmp_path):
    import subprocess
    import sys
    from types import SimpleNamespace

    import wsp.runner.session_runner as m
    real = subprocess.Popen

    def run(modes):   # per start: "up" (comes up, writes its ready file) or "exit" (dies during engine start)
        started, calls = [], []

        def popen(*a, **k):
            mode, kind = modes[len(started)], "a" if not started else "b"
            p = real([sys.executable, "-c", "import time; time.sleep(60)" if mode == "up" else "raise SystemExit(1)"],
                     start_new_session=True)
            started.append(p)
            if mode == "up":
                (tmp_path / f"{kind}.ready").write_text('{"port": 1, "pid": %d}' % p.pid)
            return p
        monkeypatch.setattr(m.subprocess, "Popen", popen)
        p3 = SimpleNamespace(cfg={"judges": {"a": {"judge": "x"}, "b": {"judge": "x"}}}, _judge_dir=lambda: tmp_path,
                             log=lambda *a: None, p2=SimpleNamespace(_judges=lambda ks: {"x": {"model": "m", "dir": "/d", "name": "x"}}))
        p3._gpu_others = lambda wait_s=0: []
        p3._judges_lock = lambda: m.Phase3._judges_lock(p3)
        p3._judges_up = lambda: m.Phase3._judges_up(p3)
        p3._judges_down = lambda: calls.append("down") or m.Phase3._judges_down(p3)   # the failure path stops them under the lock
        return p3, started, calls
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    monkeypatch.setattr("wsp.server.judge_service.JudgeClient.ping", lambda self: {})
    p3, started, calls = run(["up", "exit", "up"])   # a start-up race: the retry comes up
    assert set(m.Phase3.judges_up(p3)) == {"a", "b"} and len(started) == 3 and calls == []
    m.Phase3.judges_down(p3)
    for q in tmp_path.glob("*.ready"):
        q.unlink()
    p3, started, calls = run(["up", "exit", "exit"])   # it fails again: every judge it started is stopped
    with pytest.raises(RuntimeError, match="judge service b exited"):
        m.Phase3.judges_up(p3)
    started[0].wait(timeout=30)
    assert calls == ["down"] and not (tmp_path / "a.json").exists() and len(started) == 3






def test_gpu_placement_pins_roles_only_on_a_pod_with_enough_devices(monkeypatch):
    import wsp.runner.gpus as g
    smi = {"--query-gpu=index": [[str(i)] for i in range(8)],
           "--query-gpu=index,uuid": [[str(i), f"U{i}"] for i in range(8)],
           "--query-gpu=index,memory.used": [[str(i), "0"] for i in range(8)],
           "--query-compute-apps=pid,used_memory,gpu_uuid": [["11", "40000", "U0"], ["12", "13000", "U1"], ["13", "500", "U3"]]}
    monkeypatch.setattr(g, "_smi", lambda args: smi[args[0]])
    monkeypatch.setattr(g, "settings", lambda: {"gpus": {"min_devices": 6, "judges": "0", "oracles": "1,2,3", "jobs": 4}})
    g.plan.cache_clear()
    assert g.env("judges") == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0"} and g.devices("jobs") == [4]
    assert g.apps([0]) == ["11, 40000 MiB"] and g.apps([4]) == [] and len(g.apps()) == 3
    assert g.pick("oracles") == 2   # devices 1 and 3 already hold a process
    smi["--query-gpu=index"] = [["0"]]   # a one-GPU pod: nothing pinned, as before
    g.plan.cache_clear()
    assert g.env("judges") == {} and g.pick("oracles") is None and g.devices("jobs") is None
    g.plan.cache_clear()






def test_an_item_issued_by_two_drivers_runs_once(monkeypatch, tmp_path):
    import importlib
    import os
    import threading
    import time
    from pathlib import Path

    import wsp.runner.item_lock as il
    runs, done = [], tmp_path / "metrics.json"

    def item():   # every item skips completed outputs; the lock makes the check and the run atomic
        with il.item_lock("x.baselines", tmp_path):
            if not done.exists():
                runs.append(1)
                time.sleep(0.3)
                done.write_text("{}")
    ts = [threading.Thread(target=item) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert runs == [1]
    import wsp.runner.session_runner as m   # the CLI takes the lock for the long items
    calls = []
    monkeypatch.setattr(il, "lock_dir", lambda: tmp_path)
    monkeypatch.setattr(m, "Phase3", lambda exp, log=None: type("P", (), {"blocked_eval": lambda self, c: calls.append(c) or {}})())
    from wsp.runner import cli
    cli.main(["session", "experiments/sweep2_x.yaml", "blocked-eval", "--cond", "N1_haiku"])
    assert calls == [["N1_haiku"]] and (tmp_path / "sweep2_x.blocked-eval.lock").exists()
