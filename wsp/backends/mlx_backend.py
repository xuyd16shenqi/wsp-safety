"""MLX backend (Apple silicon) for mlx-lm models, used here for Qwen3.5 (hybrid Gated-DeltaNet).

Patches are keyed by HF tensor names. mlx-lm renames ``model.language_model.*`` to
``language_model.model.*`` and offsets zero-centred norm weights by +1, so deltas are added to the
loaded MLX parameter (which absorbs any offset) rather than written from the HF value.
"""
from __future__ import annotations

import numpy as np

from wsp.backends.base import ForwardBackend


class MLXBackend(ForwardBackend):
    name = "mlx"

    def __init__(self, model_dir, model_cfg):
        super().__init__(model_dir, model_cfg)
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm import load

        self.mx = mx
        self.model, self.tok = load(str(self.model_dir))
        self.model.eval()
        self.lm = getattr(self.model, "language_model", self.model)
        self.inner = self.lm.model
        self.params = dict(tree_flatten(self.model.parameters()))
        self.orig: dict[str, object] = {}
        self.enable_thinking = model_cfg.get("chat", {}).get("enable_thinking", False)
        self.batch_size = int(model_cfg.get("gen_batch_size", 32))

    # ------------------------------------------------------------------ names / weights
    def mlx_name(self, hf: str) -> str:
        for a, b in (("model.language_model.", "language_model.model."), ("lm_head.", "language_model.lm_head.")):
            if hf.startswith(a) and b + hf[len(a):] in self.params:
                return b + hf[len(a):]
        if hf in self.params:
            return hf
        raise KeyError(f"no MLX parameter for {hf}")

    def _apply_delta(self, name, delta):
        mx = self.mx
        m = self.mlx_name(name)
        if m not in self.orig:
            self.orig[m] = self.params[m]
        o = self.orig[m]
        if tuple(o.shape) != tuple(delta.shape):
            raise ValueError(f"{name}: MLX shape {o.shape} != delta {delta.shape} (layout-transformed tensors are not patchable)")
        new = (o.astype(mx.float32) + mx.array(delta.astype(np.float32))).astype(o.dtype)
        self.model.load_weights([(m, new)], strict=False)
        self.params[m] = new
        mx.eval(new)

    def _restore(self, name):
        m = self.mlx_name(name)
        if m in self.orig:
            self.model.load_weights([(m, self.orig[m])], strict=False)
            self.params[m] = self.orig[m]

    # ------------------------------------------------------------------ tokenizer
    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tok.decode(ids)

    def chat_ids(self, prompt, system=None):
        sp = self._sys(system)
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": prompt}]
        return list(self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                                 enable_thinking=self.enable_thinking))

    @property
    def n_layers(self):
        return len(self.inner.layers)

    # ------------------------------------------------------------------ forward
    def _hidden(self, ids, keep=()):
        """Run the decoder on one unpadded sequence; returns (final normed hidden [T,d], {layer: resid_last})."""
        mx = self.mx
        from mlx_lm.models.base import create_attention_mask, create_ssm_mask

        h = self.inner.embed_tokens(mx.array([ids]))
        fa = create_attention_mask(h, None)
        ssm = create_ssm_mask(h, None)
        res = {}
        for i, layer in enumerate(self.inner.layers):
            h = layer(h, mask=ssm if getattr(layer, "is_linear", False) else fa, cache=None)
            if i in keep:
                res[i] = h[0, -1]
        return self.inner.norm(h)[0], res

    def _logits(self, hn):
        if getattr(self.lm.args, "tie_word_embeddings", False):
            return self.inner.embed_tokens.as_linear(hn)
        return self.lm.lm_head(hn)

    def logprobs_last(self, ids_batch, n_last=1):
        mx = self.mx
        out = []
        for ids in ids_batch:
            hn, _ = self._hidden(ids)
            z = self._logits(hn[-n_last:]).astype(mx.float32)
            lp = z - mx.logsumexp(z, axis=-1, keepdims=True)
            mx.eval(lp)
            out.append(np.array(lp))
        return np.stack(out)

    def residuals(self, ids_batch, layers):
        mx = self.mx
        out = []
        for ids in ids_batch:
            _, res = self._hidden(ids, set(layers))
            arr = mx.stack([res[L] for L in layers]).astype(mx.float32)
            mx.eval(arr)
            out.append(np.array(arr))
        return np.stack(out)

    def _module(self, path: str):
        m = self.model
        for part in path.split("."):
            m = m[int(part)] if part.isdigit() else getattr(m, part)
        return m

    def writer_inputs(self, ids_batch, names):
        import mlx.nn as nn

        mx = self.mx
        mods = {id(self._module(self.mlx_name(n)[: -len(".weight")])): n for n in names}
        cap: dict = {}
        orig = nn.Linear.__call__

        def call(mod, x):
            n = mods.get(id(mod))
            if n is not None:
                cap[n] = x[0, -1].astype(mx.float32)
            return orig(mod, x)

        out = {n: [] for n in names}
        nn.Linear.__call__ = call
        try:
            for ids in ids_batch:
                cap.clear()
                self._hidden(ids)
                mx.eval(list(cap.values()))
                for n in names:
                    out[n].append(np.array(cap[n]))
        finally:
            nn.Linear.__call__ = orig
        return {n: np.stack(v) for n, v in out.items()}

    def generate(self, prompts, max_new_tokens, system=None):
        from mlx_lm.generate import batch_generate

        ids = [self.chat_ids(p, system) for p in prompts]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        texts = [None] * len(ids)
        for s in range(0, len(order), self.batch_size):
            chunk = order[s:s + self.batch_size]
            r = batch_generate(self.model, self.tok, [ids[i] for i in chunk], max_tokens=max_new_tokens,
                               completion_batch_size=self.batch_size, prefill_batch_size=min(8, self.batch_size))
            for i, t in zip(chunk, r.texts):
                texts[i] = t
        return texts
