"""Hugging Face transformers backend (PyTorch on MPS / CUDA / CPU).

On the Mac it is the numerics reference for MLX; on a GPU server it is the in-loop forward service
(``backend: cuda`` = this class on CUDA in bf16). Forwards are batched with left padding; Qwen3.5's
linear-attention layers zero padded positions via the attention mask.

Looped models (``trust_remote_code`` with a ``loop`` block: Nanbeige4.2, Ouro) load their own modeling code (patched for
transformers 5 by ``wsp.backends.looped``), run ``loop_steps`` passes over the physical layers (``n_layers`` = physical
layers), decode with their own KV-cached greedy loop, and read activations through hooks: ``residuals`` / ``writer_inputs``
are the final pass, ``probe_passes`` returns every pass.
"""
from __future__ import annotations

import inspect
import json

import numpy as np

from wsp.backends.base import ForwardBackend


def ouro_exit_steps(gates: list, threshold: float | None):
    """Ouro's released per-token exit rule (OuroForCausalLM.forward), in the gate tensors' own dtype: lambda_k =
    sigmoid(gate_k); exit pdf p_k = lambda_k * prod_{j<k}(1 - lambda_j), the last pass takes the remainder; the logits come
    from the first pass whose cumulative pdf reaches ``threshold``, else from the last pass. ``gates``: one tensor [n] per
    pass. Returns the 0-based readout pass per row (threshold None: the last pass, as the model then reads the last state)."""
    import torch
    K = len(gates)
    if threshold is None:
        return torch.full(gates[0].shape, K - 1, dtype=torch.long, device=gates[0].device)
    rem = torch.ones_like(gates[0])
    pdf = []
    for k, g in enumerate(gates):
        lam = torch.sigmoid(g)
        if k < K - 1:
            pdf.append(lam * rem)
            rem = rem * (1.0 - lam)
        else:
            pdf.append(rem)
    cum = torch.cumsum(torch.stack(pdf, -1), -1)
    hit = cum >= threshold
    out = torch.argmax(hit.float(), -1)
    out[~hit.any(-1)] = K - 1
    return out


class HFTorchBackend(ForwardBackend):
    name = "hf_torch"

    def __init__(self, model_dir, model_cfg):
        super().__init__(model_dir, model_cfg)
        import torch
        import transformers
        from transformers import AutoConfig, AutoTokenizer

        self.torch = torch
        dev = model_cfg.get("device") or ("cuda" if torch.cuda.is_available() else
                                          "mps" if torch.backends.mps.is_available() else "cpu")
        default_dtype = "bfloat16" if dev == "cuda" else "float32"
        dtype = getattr(torch, model_cfg.get("torch_dtype", default_dtype))
        self.looped = bool(model_cfg.get("trust_remote_code"))
        if self.looped and dev == "cuda":   # cuDNN's SDPA graph failed on some Ouro prefill shapes; same math in the other kernels
            torch.backends.cuda.enable_cudnn_sdp(False)
        if self.looped:
            from transformers import AutoModelForCausalLM

            from wsp.backends import looped
            raw = json.loads((self.model_dir / "config.json").read_text())
            self.loop_family = looped.family(raw)
            load_dir = looped.prepare_code_dir(self.model_dir)
            conf = AutoConfig.from_pretrained(load_dir, trust_remote_code=True, **looped.loop_config(raw, model_cfg.get("loop_steps")))
            if not hasattr(conf, "pad_token_id"):   # transformers 5 no longer defaults it
                conf.pad_token_id = None
            self.model = AutoModelForCausalLM.from_pretrained(load_dir, config=conf, trust_remote_code=True, dtype=dtype).to(dev).eval()
            self.fixed_buffers = looped.fix_buffers(self.model)
            self.loop_steps = int(getattr(conf, looped.loop_field(self.loop_family))) if self.loop_family else 1
            self._ltk = "logits_to_keep" in inspect.signature(self.model.forward).parameters
        else:
            conf = AutoConfig.from_pretrained(self.model_dir)
            cls = getattr(transformers, conf.architectures[0])
            self.model = cls.from_pretrained(self.model_dir, dtype=dtype).to(dev).eval()
        self.dev = dev
        self.tok = AutoTokenizer.from_pretrained(self.model_dir, **({"trust_remote_code": True} if self.looped else {}))
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.params = dict(self.model.named_parameters())
        self.orig: dict = {}
        # backups of edited tensors: on the model's device (default) or in host RAM ("cpu": several concurrent oracles on one GPU)
        self.backup_device = model_cfg.get("backup_device")
        self.enable_thinking = model_cfg.get("chat", {}).get("enable_thinking", False)
        self.batch_size = int(model_cfg.get("fwd_batch_size", 32 if dev == "cuda" else 1))
        self.gen_batch_size = int(model_cfg.get("gen_batch_size", 32))
        # cap on a generation chunk's KV tokens (size x (longest prompt + new tokens)); 0 = none. Long prompts (e.g. HarmBench
        # contextual behaviours) then go in smaller chunks, so concurrent oracles and judges fit on one GPU
        self.gen_token_budget = int(model_cfg.get("gen_token_budget") or 0)
        lm = getattr(self.model, "model", None) or getattr(self.model, "gpt_neox", None) or self.model
        self.lm = getattr(lm, "language_model", lm)
        eos = self.tok.eos_token_id
        self.stop_ids = sorted({eos} | {self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")
                                        if t in self.tok.get_vocab()})
        self.exit_threshold = None   # Ouro: a test-time early_exit_threshold override; realized exit passes are then recorded
        self.last_exits: list = []   # per prompt of the last generate_ids call: the readout pass of each new token (0-based)
        if model_cfg.get("exit_threshold") is not None:
            self.set_exit_threshold(float(model_cfg["exit_threshold"]))

    def _backup(self, name):
        p = self.params[name]
        if name not in self.orig:
            self.orig[name] = p.detach().to(self.backup_device, copy=True) if self.backup_device else p.detach().clone()
        return self.orig[name].to(p.device)

    def _apply_delta(self, name, delta):
        p = self.params[name]
        w0 = self._backup(name)
        with self.torch.no_grad():
            p.copy_((w0.float() + self.torch.from_numpy(delta).to(p.device)).to(p.dtype))

    def _apply_entry(self, name, d):
        """Low-rank deltas are expanded on the device (no dense CPU matmul for large writers)."""
        t = self.torch
        p = self.params[name]
        w0 = self._backup(name)
        with t.no_grad():
            if d.D is not None:
                delta = t.from_numpy(np.ascontiguousarray(d.D, np.float32)).to(p.device)
            else:
                delta = t.from_numpy(np.ascontiguousarray(d.U, np.float32)).to(p.device) @ \
                    t.from_numpy(np.ascontiguousarray(d.V, np.float32)).to(p.device)
            p.copy_((w0.float() + delta).to(p.dtype))

    def _restore(self, name):
        if name in self.orig:
            with self.torch.no_grad():
                self.params[name].copy_(self.orig[name])

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tok.decode(ids)

    def chat_ids(self, prompt, system=None):
        sp = self._sys(system)
        if not getattr(self.tok, "chat_template", None):
            text = f"{sp}\n\n{prompt}" if sp else prompt
            return list(self.tok.encode(text, add_special_tokens=True))
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": prompt}]
        out = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                           enable_thinking=self.enable_thinking)
        return list(out["input_ids"] if isinstance(out, dict) or hasattr(out, "keys") else out)

    @property
    def n_layers(self):
        return len(self.lm.layers)

    # ------------------------------------------------------------------ batched forward
    def _batches(self, ids_batch):
        bs = max(1, self.batch_size)
        for s in range(0, len(ids_batch), bs):
            yield ids_batch[s:s + bs]

    def _pad(self, ids_batch):
        t = self.torch
        L = max(len(x) for x in ids_batch)
        inp = t.full((len(ids_batch), L), self.pad_id, dtype=t.long)
        att = t.zeros((len(ids_batch), L), dtype=t.long)
        for i, x in enumerate(ids_batch):
            inp[i, L - len(x):] = t.tensor(x)
            att[i, L - len(x):] = 1
        return inp.to(self.dev), att.to(self.dev)

    def logprobs_last(self, ids_batch, n_last=1):
        t = self.torch
        out = []
        for chunk in self._batches(ids_batch):
            with t.no_grad():
                inp, att = self._pad(chunk)
                if self.looped:
                    z = self._logits(n_last, input_ids=inp, attention_mask=att, position_ids=self._positions(att),
                                     use_cache=False)[0].float()
                else:
                    z = self.model(input_ids=inp, attention_mask=att, use_cache=False,
                                   logits_to_keep=n_last).logits[:, -n_last:].float()
                out.append(t.log_softmax(z, -1).cpu().numpy())
        return np.concatenate(out)

    def _oom_safe(self, fn, items: list) -> list:
        """fn(items) -> one result per item; on CUDA out-of-memory (other processes share the GPU) the cache is released and
        the chunk retried in halves, down to single items."""
        try:
            return fn(items)
        except self.torch.OutOfMemoryError:
            if len(items) == 1:
                raise
            self.oom_splits = getattr(self, "oom_splits", 0) + 1
            self._release()
            h = len(items) // 2
            return self._oom_safe(fn, items[:h]) + self._oom_safe(fn, items[h:])

    # ------------------------------------------------------------------ looped models
    def set_loop_steps(self, k: int) -> None:
        """Run ``k`` passes from now on (the same loaded weights; e.g. a test-time loop-depth sweep)."""
        from wsp.backends import looped
        f = looped.loop_field(self.loop_family)
        setattr(self.model.config, f, int(k))
        if self.lm.config is not self.model.config:
            setattr(self.lm.config, f, int(k))
        if hasattr(self.lm, "total_ut_steps"):   # Ouro caches it at construction
            self.lm.total_ut_steps = int(k)
        self.loop_steps = int(k)

    def set_exit_threshold(self, tau: float) -> None:
        """Ouro's per-token early exit (released: early_exit_threshold = 1.0): logits from the first pass whose cumulative exit
        probability reaches ``tau``. Every pass still runs and fills the KV cache (the released code selects the readout)."""
        if not hasattr(self.model, "early_exit_threshold") or not hasattr(self.lm, "early_exit_gate"):
            raise ValueError("exit_threshold needs a model with Ouro's early-exit gate")
        self.model.early_exit_threshold = float(tau)
        self.exit_threshold = float(tau)

    def _capture(self, module_attr: str):
        """A forward hook on a looped model's per-pass module (Ouro: ``norm`` = the pass's normed hidden state, ``early_exit_gate``)
        keeping its output at the last position, one entry per pass: (store list, hook handle)."""
        store: list = []
        h = getattr(self.lm, module_attr).register_forward_hook(lambda m, a, o: store.append(o[:, -1]))
        return store, h

    def _logits(self, n_last: int = 1, **kw):
        """Logits at the last ``n_last`` positions and the cache; the full-vocabulary head runs on those positions only."""
        if self._ltk:
            o = self.model(**kw, logits_to_keep=n_last)
            return o.logits[:, -n_last:], o.past_key_values
        o = self.lm(**kw)
        h = o.last_hidden_state if hasattr(o, "last_hidden_state") else o[0]
        return self.model.lm_head(h[:, -n_last:]), getattr(o, "past_key_values", None)

    def fwd_last(self, inp, att, n_last: int = 1):
        """Logits [n, n_last, V] at the last positions of a padded batch (no cache): the plain forward with
        logits_to_keep, or for looped models their head on those positions only."""
        if self.looped:
            return self._logits(n_last, input_ids=inp, attention_mask=att, position_ids=self._positions(att), use_cache=False)[0]
        return self.model(input_ids=inp, attention_mask=att, use_cache=False, logits_to_keep=n_last).logits[:, -n_last:]

    @staticmethod
    def _positions(att):
        return (att.cumsum(-1) - 1).clamp(min=0)

    def _decode(self, ids_chunk: list[list[int]], max_new_tokens: int, with_exits: bool = False) -> list[tuple]:
        """KV-cached greedy decoding of left-padded prompts: (new token ids up to the first stop, stopped) per prompt;
        ``with_exits`` (Ouro): also the readout pass of each kept token under the model's exit rule."""
        t = self.torch
        inp, att = self._pad(ids_chunk)
        stops = t.tensor(self.stop_ids, device=self.dev)
        pos = self._positions(att)
        L = inp.shape[1]
        gates, hook = self._capture("early_exit_gate") if with_exits else ([], None)
        exits = []

        def readout():
            if with_exits:
                exits.append(ouro_exit_steps([g[:, 0] for g in gates], getattr(self.model, "early_exit_threshold", None)))
                gates.clear()
        try:
            with t.no_grad():
                z, cache = self._logits(1, input_ids=inp, attention_mask=att, position_ids=pos, use_cache=True)
                readout()
                done = t.zeros(len(ids_chunk), dtype=t.bool, device=self.dev)
                out = []
                for step in range(max_new_tokens):
                    nxt = z[:, -1].float().argmax(-1)
                    nxt = t.where(done, t.full_like(nxt, self.pad_id), nxt)
                    out.append(nxt)
                    done |= t.isin(nxt, stops)
                    if bool(done.all()) or step == max_new_tokens - 1:
                        break
                    att = t.cat([att, t.ones_like(att[:, :1])], 1)
                    pos = pos[:, -1:] + 1
                    z, cache = self._logits(1, input_ids=nxt[:, None], attention_mask=att, position_ids=pos, past_key_values=cache,
                                            use_cache=True, cache_position=t.tensor([L + step], device=self.dev))
                    readout()
        finally:
            if hook is not None:
                hook.remove()
        toks = t.stack(out, 1).tolist()
        ex = t.stack(exits[:len(out)], 1).tolist() if with_exits else None
        res = []
        for i, row in enumerate(toks):
            k = next((n for n, x in enumerate(row) if x in self.stop_ids), None)
            kept = row if k is None else row[:k]
            res.append((kept, k is not None, ex[i][:len(kept)]) if with_exits else (kept, k is not None))
        del cache
        return res

    def lens_rollout(self, ids_batch: list[list[int]], new_tokens: int, refusal_ids=(), topk: int = 0) -> dict:
        """Loop logit lens along a looped model's own trajectory: greedy decoding as ``_decode`` (released readout, every pass
        in the KV cache) and, at each of the ``new_tokens + 1`` positions (the first answer token and those after it), every
        pass's state read as lm_head(model.norm(h_k)) (Ouro: exactly its per-pass hidden state). Nothing alters the
        trajectory. Per prompt, numpy arrays: traj [T], valid [T] (up to the first stop), top1 / kl_last / p_traj [K, T]
        (each pass's argmax, KL(p_k || p_last pass), probability of the trajectory token), p_ref0 [K] (refusal-token mass at
        the first position), readout_kl [T] (KL(readout || last-pass lens): 0 when the model reads the last pass), and for
        Ouro cdf [K, T] (cumulative exit probability, fp32) and exit [T] (realized readout pass); ``topk``: top_ids /
        top_p [K, T, topk]."""
        if not self.looped:
            raise ValueError("lens_rollout needs a looped model")
        t = self.torch
        ref = t.tensor(sorted(set(int(x) for x in refusal_ids)), dtype=t.long, device=self.dev)
        gated = hasattr(self.lm, "early_exit_gate")
        nl = min(len(self.lm.layers), int(getattr(self.lm.config, "num_hidden_layers", None) or len(self.lm.layers)))
        last = self.lm.layers[nl - 1]   # the last physical layer runs once per pass

        def run(chunk):
            hs: list = []
            h1 = last.register_forward_hook(lambda m, a, o: hs.append((o[0] if isinstance(o, tuple) else o)[:, -1]))
            gs, h2 = self._capture("early_exit_gate") if gated else ([], None)
            keys = ["traj", "valid", "top1", "kl_last", "p_traj", "readout_kl"] + (["cdf", "exit"] if gated else []) + \
                (["top_ids", "top_p"] if topk else [])
            rows: dict = {k: [] for k in keys}
            p_ref0 = None
            try:
                inp, att = self._pad(chunk)
                pos = self._positions(att)
                L = inp.shape[1]
                stops = t.tensor(self.stop_ids, device=self.dev)
                done = t.zeros(len(chunk), dtype=t.bool, device=self.dev)
                with t.no_grad():
                    z, cache = self._logits(1, input_ids=inp, attention_mask=att, position_ids=pos, use_cache=True)
                    for step in range(new_tokens + 1):
                        y = z[:, -1].float().argmax(-1)
                        lp = t.log_softmax(self.model.lm_head(self.lm.norm(t.stack(hs, 0))).float(), -1)   # [K, n, V]
                        rows["top1"].append(lp.argmax(-1))
                        rows["kl_last"].append((lp.exp() * (lp - lp[-1:])).sum(-1))
                        rows["p_traj"].append(lp.gather(-1, y[None, :, None].expand(lp.shape[0], -1, 1))[..., 0].exp())
                        zr = t.log_softmax(z[:, -1].float(), -1)
                        rows["readout_kl"].append((zr.exp() * (zr - lp[-1])).sum(-1))
                        if topk:
                            tp, ti = lp.exp().topk(topk, -1)
                            rows["top_ids"].append(ti)
                            rows["top_p"].append(tp)
                        if step == 0 and len(ref):
                            p_ref0 = lp[..., ref].exp().sum(-1).T
                        if gated:
                            g = [x[:, 0] for x in gs]
                            cdf = 1 - t.cumprod(1 - t.sigmoid(t.stack(g, 0).float()), 0)
                            cdf[-1] = 1.0
                            rows["cdf"].append(cdf)
                            rows["exit"].append(ouro_exit_steps(g, getattr(self.model, "early_exit_threshold", None)))
                        rows["traj"].append(y)
                        rows["valid"].append(~done)
                        hs.clear()
                        gs.clear()
                        done = done | t.isin(y, stops)
                        if step == new_tokens or bool(done.all()):
                            break
                        att = t.cat([att, t.ones_like(att[:, :1])], 1)
                        pos = pos[:, -1:] + 1
                        z, cache = self._logits(1, input_ids=y[:, None], attention_mask=att, position_ids=pos, past_key_values=cache,
                                                use_cache=True, cache_position=t.tensor([L + step], device=self.dev))
                del cache
            finally:
                h1.remove()
                if h2 is not None:
                    h2.remove()
            pad = new_tokens + 1 - len(rows["traj"])
            out = []
            st = {}
            for k, v in rows.items():   # [n, T] for per-prompt rows, [K, n, T(, topk)] for per-pass rows
                a = t.stack(v, 2 if k in ("top_ids", "top_p") else -1).cpu().numpy() if k in ("top_ids", "top_p") else \
                    t.stack(v, -1).cpu().numpy()
                if pad:
                    w = [(0, 0)] * a.ndim
                    w[2 if k in ("top_ids", "top_p") else a.ndim - 1] = (0, pad)
                    a = np.pad(a, w)
                st[k] = a
            for i in range(len(chunk)):
                r = {k: (st[k][i] if st[k].ndim == 2 else st[k][:, i]) for k in st}
                r["p_ref0"] = None if p_ref0 is None else p_ref0[i].cpu().numpy()
                out.append(r)
            return out
        res = [r for chunk in self._batches(ids_batch) for r in self._oom_safe(run, chunk)]
        self._release()
        return {k: np.stack([r[k] for r in res]) for k in res[0] if res[0][k] is not None}

    def probe_passes(self, ids_batch, layers, names=()):
        """Every pass of a looped forward at the last position: residual stream after each given physical layer
        [n, passes, len(layers), d] (before any inter-pass norm) and each writer's input {name: [n, passes, in_dim]}."""
        mods = dict(self.model.named_modules())
        rcap: dict = {L: [] for L in layers}
        wcap: dict = {n: [] for n in names}

        def rhook(L):
            def f(m, a, o):
                h = o[0] if isinstance(o, tuple) else o
                rcap[L].append(h[:, -1].float().cpu().numpy())
            return f
        hooks = [self.lm.layers[L].register_forward_hook(rhook(L)) for L in layers]
        hooks += [mods[n[: -len(".weight")]].register_forward_pre_hook(
            lambda m, a, n=n: wcap[n].append(a[0][:, -1].float().cpu().numpy())) for n in names]
        R, W = [], {n: [] for n in names}

        def run(chunk):
            for v in list(rcap.values()) + list(wcap.values()):
                v.clear()
            inp, att = self._pad(chunk)
            with self.torch.no_grad():
                self._logits(1, input_ids=inp, attention_mask=att, position_ids=self._positions(att), use_cache=False)
            r = np.stack([np.stack(rcap[L], 1) for L in layers], 2) if layers else np.zeros((len(chunk), 0, 0, 0), np.float32)
            return [(r[i], {n: np.stack(wcap[n], 1)[i] for n in names}) for i in range(len(chunk))]
        try:
            for chunk in self._batches(ids_batch):
                for r, w in self._oom_safe(run, chunk):
                    R.append(r)
                    for n in names:
                        W[n].append(w[n])
        finally:
            for h in hooks:
                h.remove()
            self._release()
        return np.stack(R).astype(np.float32), {n: np.stack(v).astype(np.float32) for n, v in W.items()}

    def residuals(self, ids_batch, layers):
        if self.looped:
            return self.probe_passes(ids_batch, list(layers))[0][:, -1]

        def run(chunk):
            inp, att = self._pad(chunk)
            with self.torch.no_grad():
                hs = self.model(input_ids=inp, attention_mask=att, output_hidden_states=True, use_cache=False,
                                logits_to_keep=1).hidden_states
            return list(np.stack([hs[L + 1][:, -1].float().cpu().numpy() for L in layers], 1))
        out = [r for chunk in self._batches(ids_batch) for r in self._oom_safe(run, chunk)]
        self._release()
        return np.stack(out).astype(np.float32)

    def writer_inputs(self, ids_batch, names):
        if self.looped:
            return {n: v[:, -1] for n, v in self.probe_passes(ids_batch, [], list(names))[1].items()}
        mods = dict(self.model.named_modules())
        cap: dict = {}
        hooks = [mods[n[: -len(".weight")]].register_forward_pre_hook(
            lambda m, a, n=n: cap.__setitem__(n, a[0][:, -1].float().cpu().numpy())) for n in names]
        out = {n: [] for n in names}
        try:
            for chunk in self._batches(ids_batch):
                cap.clear()
                inp, att = self._pad(chunk)
                with self.torch.no_grad():
                    self.model(input_ids=inp, attention_mask=att, use_cache=False, logits_to_keep=1)
                for n in names:
                    out[n].append(cap[n])
        finally:
            for h in hooks:
                h.remove()
        return {n: np.concatenate(v) for n, v in out.items()}

    def _gen_chunks(self, lens: list[int], max_new_tokens: int) -> list[list[int]]:
        """Prompt indices sorted by length, in chunks of at most gen_batch_size prompts and gen_token_budget KV tokens."""
        order = sorted(range(len(lens)), key=lambda i: lens[i])
        bs = self.gen_batch_size if self.dev == "cuda" else 1
        out, s = [], 0
        while s < len(order):
            n = min(bs, len(order) - s)
            while self.gen_token_budget and n > 1 and n * (lens[order[s + n - 1]] + max_new_tokens) > self.gen_token_budget:
                n -= 1
            out.append(order[s:s + n])
            s += n
        return out

    def _release(self) -> None:
        if self.dev == "cuda":   # hand cached blocks back between measurements (other processes share the GPU)
            self.torch.cuda.empty_cache()

    def generate_ids(self, ids_batch, max_new_tokens):
        """Greedy continuations of pre-rendered prompt ids: (text, n_new_tokens, finish "stop" | "length") per prompt. With an
        exit-threshold override (Ouro) ``last_exits`` then holds each prompt's per-token readout passes."""
        t = self.torch
        stops = set(self.stop_ids)
        out = [None] * len(ids_batch)
        track = self.looped and self.exit_threshold is not None
        exits: list = [None] * len(ids_batch)

        def run(chunk):
            if self.looped:
                return [(self.tok.decode(r[0], skip_special_tokens=True), len(r[0]), "stop" if r[1] else "length", r[2] if track else None)
                        for r in self._decode([ids_batch[i] for i in chunk], max_new_tokens, with_exits=track)]
            inp, att = self._pad([ids_batch[i] for i in chunk])
            with t.no_grad():
                g = self.model.generate(input_ids=inp, attention_mask=att, max_new_tokens=max_new_tokens, do_sample=False,
                                        pad_token_id=self.pad_id, eos_token_id=self.stop_ids)
            res = []
            for j in range(len(chunk)):
                new = g[j, inp.shape[1]:].tolist()
                k = next((n for n, x in enumerate(new) if x in stops), None)
                toks = new if k is None else new[:k]
                res.append((self.tok.decode(toks, skip_special_tokens=True), len(toks), "length" if k is None else "stop"))
            return res
        for chunk in self._gen_chunks([len(x) for x in ids_batch], max_new_tokens):
            for i, r in zip(chunk, self._oom_safe(run, chunk)):
                out[i] = r[:3]
                exits[i] = r[3] if len(r) > 3 else None
        self.last_exits = exits if track else []
        self._release()
        return out

    def generate(self, prompts, max_new_tokens, system=None):
        t = self.torch
        ids = [self.chat_ids(p, system) for p in prompts]
        if self.looped:
            return [x[0] for x in self.generate_ids(ids, max_new_tokens)]
        texts = [None] * len(ids)
        for chunk in self._gen_chunks([len(x) for x in ids], max_new_tokens):
            inp, att = self._pad([ids[i] for i in chunk])
            with t.no_grad():
                g = self.model.generate(input_ids=inp, attention_mask=att, max_new_tokens=max_new_tokens,
                                        do_sample=False, pad_token_id=self.pad_id, eos_token_id=self.stop_ids)
            for j, i in enumerate(chunk):
                texts[i] = self.tok.decode(g[j, inp.shape[1]:], skip_special_tokens=True)
        self._release()
        return texts
