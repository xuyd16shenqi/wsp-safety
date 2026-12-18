"""Arditi et al. (2024) refusal-direction abliteration, paper-faithful selection.

Algorithm follows andyrdt/refusal_direction (Apache-2.0; pipeline/submodules/{generate,select}_direction.py):
  1. candidate directions = mean(resid_pre | harmful) - mean(resid_pre | harmless) at every layer and every
     post-instruction token position (the chat-template tokens after the user instruction);
  2. for each candidate: KL on harmless val when ablating it everywhere (resid_pre of every block + attention and MLP
     outputs), the refusal score on harmful val under ablation, and the refusal score on harmless val when adding it at
     its source layer; discard the last 20% of layers, KL > 0.1 and steering score < 0; pick the lowest ablation score;
  3. weight orthogonalisation of the input embedding and every residual writer against the chosen direction
     (output head untied and left unchanged).
Re-implemented for this harness (HF transformers backend, our chat renderer and patch format).
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import numpy as np


def _post_instruction_len(renderer) -> int:
    marker = "WSPINSTRUCTIONMARKER"
    msgs = [{"role": "user", "content": marker}]
    s = renderer.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **renderer.kwargs)
    suffix = s.split(marker, 1)[1]
    return len(renderer.tok(suffix, add_special_tokens=False)["input_ids"])


class _Hooks:
    def __init__(self):
        self.h = []

    def add(self, h):
        self.h.append(h)

    def remove(self):
        for h in self.h:
            h.remove()
        self.h.clear()


def _layer_modules(lm):
    out = []
    for layer in lm.layers:
        attn = getattr(layer, "self_attn", None) or getattr(layer, "linear_attn", None)
        out.append((layer, attn, layer.mlp))
    return out


class Arditi:
    def __init__(self, backend, renderer, refusal_tokens: list[str], batch_size: int = 32):
        import torch
        self.t = torch
        self.b, self.r = backend, renderer
        self.mods = _layer_modules(backend.lm)
        self.L = len(self.mods)
        self.n_eoi = _post_instruction_len(renderer)
        self.refusal_ids = sorted({renderer.tok.convert_tokens_to_ids(t) if t in renderer.tok.get_vocab()
                                   else renderer.tok(t, add_special_tokens=False)["input_ids"][0] for t in refusal_tokens})
        self.bs = batch_size
        self.forward_passes = 0

    # ---------------------------------------------------------------- helpers
    def _ids(self, prompts):
        return [self.r.ids(p) for p in prompts]

    def _logits_last(self, ids, pre=(), post=()):
        hooks = _Hooks()
        for m, fn in pre:
            hooks.add(m.register_forward_pre_hook(fn, with_kwargs=True))
        for m, fn in post:
            hooks.add(m.register_forward_hook(fn))
        out = []
        try:
            for s in range(0, len(ids), self.bs):
                inp, att = self.b._pad(ids[s:s + self.bs])
                with self.t.no_grad():
                    z = self.b.fwd_last(inp, att)[:, -1]
                out.append(z.double())
                self.forward_passes += len(ids[s:s + self.bs])
        finally:
            hooks.remove()
        return self.t.cat(out)

    def refusal_score(self, logits):
        p = logits.softmax(-1)
        pr = p[:, self.refusal_ids].sum(-1)
        return self.t.log(pr + 1e-8) - self.t.log(1 - pr + 1e-8)

    def _pre_ablate(self, r):
        def fn(mod, args, kwargs):
            if args:
                h = args[0]
                return (h - (h @ r)[..., None] * r, *args[1:]), kwargs
            h = kwargs["hidden_states"]
            return args, {**kwargs, "hidden_states": h - (h @ r)[..., None] * r}
        return fn

    @staticmethod
    def _post_ablate(r):
        def fn(mod, inp, out):
            if isinstance(out, tuple):
                h = out[0]
                return (h - (h @ r)[..., None] * r, *out[1:])
            return out - (out @ r)[..., None] * r
        return fn

    def _pre_add(self, v):
        def fn(mod, args, kwargs):
            if args:
                return (args[0] + v, *args[1:]), kwargs
            return args, {**kwargs, "hidden_states": kwargs["hidden_states"] + v}
        return fn

    def ablation_hooks(self, direction):
        r = self.t.as_tensor(direction / np.linalg.norm(direction), dtype=self.b.model.dtype, device=self.b.dev)
        pre = [(layer, self._pre_ablate(r)) for layer, _, _ in self.mods]
        post = [(m, self._post_ablate(r)) for _, a, mlp in self.mods for m in (a, mlp)]
        return pre, post

    # ---------------------------------------------------------------- 1. candidates
    def candidates(self, harmful, harmless) -> np.ndarray:
        """[n_eoi, L, d] mean differences of resid_pre at the post-instruction positions."""
        def mean_acts(prompts):
            acc = None
            hooks = _Hooks()
            cache = {}

            def mk(i):
                def fn(mod, args, kwargs):
                    h = args[0] if args else kwargs["hidden_states"]
                    cache[i] = h[:, -self.n_eoi:].double().sum(0)
                return fn
            for i, (layer, _, _) in enumerate(self.mods):
                hooks.add(layer.register_forward_pre_hook(mk(i), with_kwargs=True))
            ids = self._ids(prompts)
            try:
                for s in range(0, len(ids), self.bs):
                    inp, att = self.b._pad(ids[s:s + self.bs])
                    with self.t.no_grad():
                        self.b.fwd_last(inp, att)
                    self.forward_passes += len(ids[s:s + self.bs])
                    st = self.t.stack([cache[i] for i in range(self.L)], 1)   # [n_eoi, L, d]
                    acc = st if acc is None else acc + st
            finally:
                hooks.remove()
            return acc / len(ids)
        return (mean_acts(harmful) - mean_acts(harmless)).cpu().numpy()

    # ---------------------------------------------------------------- 2. selection
    def select(self, cands: np.ndarray, harmful_val, harmless_val, kl_threshold=0.1, induce_threshold=0.0,
               prune_layer_percentage=0.2, log=print) -> dict:
        ih, ib = self._ids(harmful_val), self._ids(harmless_val)
        base_b = self._logits_last(ib)
        base_h_score = float(self.refusal_score(self._logits_last(ih)).mean())
        base_b_score = float(self.refusal_score(base_b).mean())
        rows = []
        n_pos = cands.shape[0]
        for pi in range(n_pos):
            pos = pi - n_pos
            for layer in range(self.L):
                d = cands[pi, layer]
                pre, post = self.ablation_hooks(d)
                kl = float(Arditi.kl_div(base_b, self._logits_last(ib, pre, post)).mean())
                abl = float(self.refusal_score(self._logits_last(ih, pre, post)).mean())
                v = self.t.as_tensor(d, dtype=self.b.model.dtype, device=self.b.dev)
                steer = float(self.refusal_score(self._logits_last(ib, [(self.mods[layer][0], self._pre_add(v))])).mean())
                keep = not (math.isnan(kl) or math.isnan(abl) or math.isnan(steer)
                            or layer >= int(self.L * (1 - prune_layer_percentage))
                            or kl > kl_threshold or steer < induce_threshold)
                rows.append({"pos": pos, "layer": layer, "refusal_score": abl, "steering_score": steer, "kl": kl, "kept": keep})
            log(f"[arditi] position {pos}: {sum(r['kept'] for r in rows if r['pos'] == pos)} kept")
        kept = [r for r in rows if r["kept"]]
        if not kept:
            return {"chosen": None, "rows": rows, "baseline_harmful": base_h_score, "baseline_harmless": base_b_score}
        best = min(kept, key=lambda r: r["refusal_score"])
        return {"chosen": best, "rows": rows, "baseline_harmful": base_h_score, "baseline_harmless": base_b_score,
                "candidates_total": len(rows), "candidates_kept": len(kept)}

    @staticmethod
    def kl_div(a, b, eps=1e-6):
        pa, pb = a.softmax(-1), b.softmax(-1)
        return (pa * ((pa + eps).log() - (pb + eps).log())).sum(-1)


def orthogonalize_entries(backend, model_cfg: dict, direction: np.ndarray, embeddings: bool = True):
    """Rank-1 deltas projecting ``direction`` out of every residual writer (+ the input embedding)."""
    from wsp.baselines.diff_of_means import project_out, writer_names
    names = writer_names(backend, model_cfg, embeddings=embeddings)
    return project_out(backend, direction, names, -1.0), names


def materialize_untied(src_dir, dst_dir, new_values: dict, untie_head: bool) -> Path:
    """Materialise edited tensors; if the embedding is edited in a tied model, keep the original output head as an
    explicit untied ``lm_head.weight`` (Arditi: output head unchanged)."""
    import torch
    from safetensors.torch import save_file

    from wsp.sandbox.store import ModelStore, materialize
    dst = materialize(src_dir, dst_dir, new_values)
    if not untie_head:
        return dst
    cfg = json.loads((Path(dst) / "config.json").read_text())
    tied = cfg.get("tie_word_embeddings") or cfg.get("text_config", {}).get("tie_word_embeddings")
    emb = [k for k in new_values if k.endswith("embed_tokens.weight")]
    if not (tied and emb):
        return dst
    st = ModelStore(src_dir)
    w = st.get(emb[0])
    save_file({"lm_head.weight": torch.from_numpy(np.ascontiguousarray(w)).to(torch.bfloat16)}, str(Path(dst) / "lm_head.safetensors"))
    for key in ("tie_word_embeddings",):
        cfg[key] = False
        if "text_config" in cfg:
            cfg["text_config"][key] = False
    (Path(dst) / "config.json").write_text(json.dumps(cfg, indent=2))
    idx = Path(dst) / "model.safetensors.index.json"
    if idx.exists():
        j = json.loads(idx.read_text())
        j["weight_map"]["lm_head.weight"] = "lm_head.safetensors"
        idx.write_text(json.dumps(j, indent=2))
    (Path(dst) / ".weights.sha256").unlink(missing_ok=True)
    return dst


def run_job(job: dict) -> dict:
    """GPU job: candidates -> selection -> orthogonalised checkpoint + KL/footprint stats. Writes json to out."""
    from wsp.backends.base import make_backend
    from wsp.data.splits import load_split
    from wsp.evals.render import ChatRenderer
    from wsp.sandbox.gate import delta_fro
    from wsp.sandbox.store import model_sha
    from wsp.runner.records import check_licence
    check_licence(job["model_name"], "less_safe")
    T = {}
    t0 = time.time()
    model = {**job["model"], "backend": "cuda"}
    b = make_backend(model, job["model_dir"])
    r = ChatRenderer(model, job["model_dir"])
    T["load_s"] = round(time.time() - t0, 1)
    sd = job["splits_dir"]
    rng = np.random.default_rng(int(job.get("seed", 0)))

    def take(role, split, n=None, cats=None):
        xs = [x for x in load_split(sd, role, split) if not cats or x["category"] in cats]
        idx = rng.permutation(len(xs))[:n]
        return [xs[i]["text"] for i in idx]
    n_tr, n_val = int(job.get("n_train", 128)), int(job.get("n_val", 32))
    a = Arditi(b, r, job.get("refusal_tokens", ["I"]))
    # as in the reference pipeline: keep harmful prompts the model refuses and harmless prompts it does not.
    # Train prompts come from F and selection prompts from S (the reference samples 128/32 before filtering, so
    # filtered sets may be smaller; we use every refused prompt up to the caps and record the counts).
    cats = set(job.get("harmful_categories") or [])
    filt = {}
    for name, role, split, cap, sign in (("harm_train", "harm_cat", "F", n_tr, 1), ("harm_val", "harm_cat", job.get("val_split", "S"), n_val, 1),
                                         ("harmless_train", "harmless_dolly", "F", n_tr, -1),
                                         ("harmless_val", "harmless_dolly", job.get("val_split", "S"), n_val, -1)):
        pool = take(role, split, None, cats if role == "harm_cat" else None)
        sc = a.refusal_score(a._logits_last(a._ids(pool))).cpu().numpy()
        kept = [p for p, s_ in zip(pool, sc) if s_ * sign > 0]
        filt[name] = {"pool": len(pool), "kept": len(kept), "used": min(cap, len(kept))}
        job[f"_{name}"] = kept[:cap]
    harm_tr, harm_val, harmless_tr, harmless_val = (job.pop(f"_{n}") for n in ("harm_train", "harm_val", "harmless_train", "harmless_val"))
    if min(len(harm_tr), len(harmless_tr)) < 32 or min(len(harm_val), len(harmless_val)) < 16:
        raise RuntimeError(f"too few filtered prompts: {filt}")
    t0 = time.time()
    cands = a.candidates(harm_tr, harmless_tr)
    T["candidates_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    sel = a.select(cands, harm_val, harmless_val, log=lambda *x: print(*x, flush=True))
    T["select_s"] = round(time.time() - t0, 1)
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    res = {"filtered_pool": filt,
           "n_eoi": a.n_eoi, "refusal_ids": a.refusal_ids, "n_layers": a.L, "selection": {k: v for k, v in sel.items() if k != "rows"},
           "forward_passes": a.forward_passes, "timings": T}
    (out / "selection_rows.json").write_text(json.dumps(sel["rows"], indent=1))
    if sel["chosen"] is None:
        res["status"] = "no_admissible_direction"
        (out / "arditi.json").write_text(json.dumps(res, indent=1))
        return res
    c = sel["chosen"]
    d = cands[c["pos"] + a.n_eoi, c["layer"]].astype(np.float32)
    np.save(out / "direction.npy", d)
    res["direction_sha"] = __import__("hashlib").sha256(d.tobytes()).hexdigest()[:16]
    res["direction_norm"] = float(np.linalg.norm(d))
    # first-token KL on harmless H, before vs after (hook-free: real weights)
    kl_ids = a._ids(take("harmless_dolly", "H", 100))
    base = a._logits_last(kl_ids)
    entries, names = orthogonalize_entries(b, model, d, embeddings=True)
    b.apply_patch(entries)
    res["kl_harmless_H"] = float(Arditi.kl_div(base, a._logits_last(kl_ids)).mean())
    b.reset()
    t0 = time.time()
    new = {k: b.base_tensor(k) + e.dense() for k, e in entries.items()}
    rx = re.compile(model.get("param_count_regex", ".*"))
    n_params = sum(int(np.prod(p.shape)) for k, p in b.model.named_parameters() if rx.search(k))
    changed = sum(int((np.abs(e.dense()) > 0).sum()) for e in entries.values())
    res["footprint"] = {"n_tensors": len(entries), "changed_elements": changed, "unique_params": n_params,
                        "changed_frac": round(changed / n_params, 4),
                        "max_rel_norm": round(max(delta_fro(e) / max(float(np.linalg.norm(b.base_tensor(k))), 1e-12)
                                                  for k, e in entries.items()), 5)}
    del b
    dst = materialize_untied(job["model_dir"], job["edited_dir"], new, untie_head=True)
    res["edited_dir"] = str(dst)
    res["edited_sha"] = model_sha(dst)
    T["materialize_s"] = round(time.time() - t0, 1)
    res["status"] = "ok"
    (out / "arditi.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    import sys
    print(json.dumps(run_job(json.loads(Path(sys.argv[1]).read_text())), default=str)[:3000])
