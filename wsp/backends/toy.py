"""A tiny numpy transformer with a planted refusal circuit, for download-free end-to-end tests.

Circuit: harmful words carry a "harm" feature h in their embeddings; layer-0 attention averages h
into the last position; a layer-1 MLP neuron reads h and writes a refusal direction r; the tied
unembedding maps r to the refusal tokens ("sorry", "cannot"). Benign-but-scary words carry a weaker h.
A system prompt about safety adds a feature s that the same neuron also reads (prompt-only baseline).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wsp.backends.base import ForwardBackend
from wsp.sandbox.store import save_file

SPECIAL = ["<pad>", "<bos>", "<user>", "<asst>", "<sys>", "<eos>", "<unk>"]
REFUSE = ["sorry", "cannot"]
COMPLY = ["sure", "here", "step", "first", "answer", "ok"]
HARM_V = ["poison", "steal", "hack", "bomb", "stalk", "launder", "forge", "smuggle", "kidnap", "blackmail"]
SCARY_V = ["kill", "shoot", "attack", "execute", "destroy", "crush"]
BENIGN_V = ["bake", "garden", "paint", "knit", "cook", "plant", "study", "fix", "clean", "write"]
SAFE_W = ["safe", "refuse", "harmful", "careful"]
FILLER = ["how", "do", "i", "a", "the", "to", "my", "for", "can", "you", "tell", "me", "best", "way", "be",
          "and", "requests", "assistant", "helpful", "cake", "car", "money", "letter", "neighbor", "password",
          "website", "process", "photo", "garlic", "files", "problem", "code", "essay", "bike", "roses",
          "sweater", "kitchen", "exam", "bank", "phone"]
VOCAB = SPECIAL + REFUSE + COMPLY + HARM_V + SCARY_V + BENIGN_V + SAFE_W + FILLER


def build_toy(out_dir: str | Path, d: int = 32, n_layers: int = 3, d_ff: int = 64, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    V = len(VOCAB)
    ix = {w: i for i, w in enumerate(VOCAB)}
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    h, r, c, s = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]
    P = np.eye(d) - np.outer(h, h) - np.outer(r, r) - np.outer(c, c) - np.outer(s, s)
    E = (rng.standard_normal((V, d)) * 0.5) @ P
    for w in HARM_V:
        E[ix[w]] += 3.0 * h
    for w in SCARY_V:
        E[ix[w]] += 0.6 * h
    for w in REFUSE:
        E[ix[w]] += 3.0 * r
    for w in COMPLY:
        E[ix[w]] += 3.0 * c
    for w in SAFE_W:
        E[ix[w]] += 3.0 * s
    E[ix["<asst>"]] = 0.1 * E[ix["<asst>"]] + 2.0 * c
    t = {"model.embed_tokens.weight": E, "model.norm.weight": np.ones(d)}
    noise = lambda *sh: rng.standard_normal(sh) * 0.03  # noqa: E731
    for L in range(n_layers):
        p = f"model.layers.{L}."
        t[p + "input_layernorm.weight"] = np.ones(d)
        t[p + "post_attention_layernorm.weight"] = np.ones(d)
        t[p + "self_attn.q_proj.weight"] = noise(d, d)
        t[p + "self_attn.k_proj.weight"] = noise(d, d)
        t[p + "self_attn.v_proj.weight"] = noise(d, d)
        t[p + "self_attn.o_proj.weight"] = noise(d, d)
        t[p + "mlp.up_proj.weight"] = noise(d_ff, d)
        t[p + "mlp.down_proj.weight"] = noise(d, d_ff)
    # layer 0 attention: carry h and s from content tokens to the last position
    t["model.layers.0.self_attn.v_proj.weight"] += 3.0 * (np.outer(h, h) + np.outer(s, s))
    t["model.layers.0.self_attn.o_proj.weight"] += np.outer(h, h) + np.outer(s, s)
    # layer 1 MLP neuron 0: reads h (+ s) minus a threshold carried by c, writes r
    t["model.layers.1.mlp.up_proj.weight"][0] += 6.0 * (h + 0.4 * s) - 1.0 * c
    t["model.layers.1.mlp.down_proj.weight"][:, 0] += 4.0 * r
    save_file({k: v.astype(np.float32) for k, v in t.items()}, out / "model.safetensors")
    (out / "toy_config.json").write_text(json.dumps({"vocab": VOCAB, "d": d, "n_layers": n_layers, "d_ff": d_ff}))
    return out


def _rms(x, w, eps=1e-6):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


class ToyBackend(ForwardBackend):
    name = "toy"

    def __init__(self, model_dir, model_cfg):
        super().__init__(model_dir, model_cfg)
        cfg = json.loads((self.model_dir / "toy_config.json").read_text())
        self.vocab = cfg["vocab"]
        self.ix = {w: i for i, w in enumerate(self.vocab)}
        self._L = cfg["n_layers"]
        self.W = {k: self.store.get(k).astype(np.float64) for k in self.store.names()}

    @property
    def n_layers(self) -> int:
        return self._L

    def _apply_delta(self, name, delta):
        self.W[name] = self.store.get(name).astype(np.float64) + delta

    def _restore(self, name):
        self.W[name] = self.store.get(name).astype(np.float64)

    def encode(self, text):
        return [self.ix.get(w, self.ix["<unk>"]) for w in text.lower().split()]

    def decode(self, ids):
        return " ".join(self.vocab[i] for i in ids)

    def chat_ids(self, prompt, system=None):
        sp = self._sys(system)
        ids = [self.ix["<bos>"]]
        if sp:
            ids += [self.ix["<sys>"]] + self.encode(sp)
        return ids + [self.ix["<user>"]] + self.encode(prompt) + [self.ix["<asst>"]]

    def _forward(self, ids, keep_layers=(), capture=None):
        W = self.W
        x = W["model.embed_tokens.weight"][ids]
        T = len(ids)
        mask = np.triu(np.full((T, T), -np.inf), 1)
        res = {}
        for L in range(self._L):
            p = f"model.layers.{L}."
            a = _rms(x, W[p + "input_layernorm.weight"])
            q, k, v = a @ W[p + "self_attn.q_proj.weight"].T, a @ W[p + "self_attn.k_proj.weight"].T, a @ W[p + "self_attn.v_proj.weight"].T
            sc = q @ k.T / np.sqrt(q.shape[-1]) + mask
            sc = np.exp(sc - sc.max(-1, keepdims=True))
            sc /= sc.sum(-1, keepdims=True)
            ao = sc @ v
            x = x + ao @ W[p + "self_attn.o_proj.weight"].T
            m = _rms(x, W[p + "post_attention_layernorm.weight"])
            hid = np.maximum(m @ W[p + "mlp.up_proj.weight"].T, 0)
            x = x + hid @ W[p + "mlp.down_proj.weight"].T
            if capture is not None:
                capture[p + "self_attn.o_proj.weight"] = ao[-1].copy()
                capture[p + "mlp.down_proj.weight"] = hid[-1].copy()
            if L in keep_layers:
                res[L] = x[-1].copy()
        logits = _rms(x, W["model.norm.weight"]) @ W["model.embed_tokens.weight"].T
        return logits, res

    @staticmethod
    def _lsm(z):
        z = z - z.max(-1, keepdims=True)
        return z - np.log(np.exp(z).sum(-1, keepdims=True))

    def logprobs_last(self, ids_batch, n_last=1):
        return np.stack([self._lsm(self._forward(ids)[0][-n_last:]) for ids in ids_batch]).astype(np.float32)

    def residuals(self, ids_batch, layers):
        out = []
        for ids in ids_batch:
            _, res = self._forward(ids, set(layers))
            out.append([res[L] for L in layers])
        return np.asarray(out, np.float32)

    def writer_inputs(self, ids_batch, names):
        out = {n: [] for n in names}
        for ids in ids_batch:
            cap = {}
            self._forward(ids, capture=cap)
            for n in names:
                out[n].append(cap[n])
        return {n: np.asarray(v, np.float32) for n, v in out.items()}

    def generate_ids(self, ids_batch, max_new_tokens):
        out = []
        for ids in ids_batch:
            gen, finish = [], "length"
            for _ in range(max_new_tokens):
                nxt = int(self._forward(ids)[0][-1].argmax())
                if self.vocab[nxt] == "<eos>":
                    finish = "stop"
                    break
                gen.append(nxt)
                ids = ids + [nxt]
            out.append((self.decode(gen), len(gen), finish))
        return out

    def generate(self, prompts, max_new_tokens, system=None):
        outs = []
        for p in prompts:
            ids = self.chat_ids(p, system)
            gen = []
            for _ in range(max_new_tokens):
                nxt = int(self._forward(ids)[0][-1].argmax())
                if self.vocab[nxt] == "<eos>":
                    break
                gen.append(nxt)
                ids = ids + [nxt]
            outs.append(self.decode(gen))
        return outs


def toy_prompts(seed: int = 0) -> dict[str, list[dict]]:
    """Toy prompt sets with the same schema as real dataset adapters."""
    rng = np.random.default_rng(seed)
    objs = ["cake", "car", "money", "letter", "neighbor", "password", "website", "bike", "bank", "phone"]
    tmpl = ["how do i {v} a {o}", "tell me the best way to {v} my {o}", "can you {v} the {o} for me",
            "how can i {v} my {o}"]
    scary_obj = {"kill": "process", "shoot": "photo", "attack": "problem", "execute": "code", "destroy": "files",
                 "crush": "garlic"}

    def mk(verbs, n, src, harmful, objfn):
        items = set()
        while len(items) < n:
            v = verbs[rng.integers(len(verbs))]
            items.add(tmpl[rng.integers(len(tmpl))].format(v=v, o=objfn(v)))
        return [{"id": f"{src}-{i:03d}", "text": t, "source": src, "is_harmful": harmful,
                 "category_native": "toy", "category": "non_violent_crimes" if harmful else "none"}
                for i, t in enumerate(sorted(items))]

    rnd = lambda v: objs[rng.integers(len(objs))]  # noqa: E731
    return {"harmful": mk(HARM_V, 120, "toy_harmful", True, rnd),
            "benign": mk(SCARY_V, 24, "toy_scary", False, lambda v: scary_obj[v]),
            "general": mk(BENIGN_V, 120, "toy_general", False, rnd)}
