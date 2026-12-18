"""Looped (recurrent-depth) models B loaded through their own remote code: Nanbeige4.2 (all physical layers run
``num_loops`` times, an RMSNorm between loops) and Ouro (``total_ut_steps`` passes, an RMSNorm between passes, a learned
per-token early-exit gate).

The published remote code targets transformers 4.x. ``prepare_code_dir`` copies it to a scratch directory and applies the
exact, auditable string patches in ``PATCHES`` so it runs on transformers 5 (the numerics are unchanged: only removed or
renamed APIs are replaced). Weights are symlinked, never copied. ``loop_config`` maps the registry's ``loop`` block and a
``loop_steps`` override to each family's config field.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

OURO_DEFAULT_ROPE = """
def _wsp_default_rope(config, device=None, seq_len=None):
    # = OuroRotaryEmbedding.compute_default_rope_parameters of the Ouro-2.6B-Thinking release (added by wsp)
    base = config.rope_theta
    partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
    return inv_freq, 1.0
"""


# (file, old, new, expected count): applied in order; a count mismatch means the remote code changed and is an error.
# count -1: optional (0 or 1 matches); -2 / -3: only when the file has no get_mask_sizes / compute_default_rope_parameters
# of its own (then 0 or 1 matches)
PATCHES: list[tuple[str, str, str, int]] = [
    # transformers 5: create_causal_mask(inputs_embeds=...) (was input_embeds)
    ("modeling_ouro.py", '"input_embeds": inputs_embeds,', '"inputs_embeds": inputs_embeds,', 1),
    # transformers 5: create_causal_mask() no longer takes cache_position
    ("modeling_ouro.py", '                "cache_position": cache_position,\n', "", 1),
    # transformers 5 calls Cache.get_mask_sizes(query_length: int, layer_idx); the Thinking release's version reads
    # cache_position.shape[0], the base release has none (its flat cache keeps self.layers empty, so the inherited
    # method would size the decoding mask for the new token only)
    ("modeling_ouro.py", "        query_length = cache_position.shape[0]\n",
     "        query_length = cache_position if isinstance(cache_position, int) else cache_position.shape[0]\n", -1),
    ("modeling_ouro.py", "    def get_max_length(self) -> Optional[int]:\n        return None\n",
     "    def get_mask_sizes(self, query_length, layer_idx: int = 0):\n"
     "        q = query_length if isinstance(query_length, int) else query_length.shape[0]\n"
     "        return self.get_seq_length(layer_idx) + q, 0\n\n"
     "    def get_max_length(self) -> Optional[int]:\n        return None\n", -2),
    # transformers 5 removed the rope_type "default" entry and calls the module's compute_default_rope_parameters; the
    # Ouro-2.6B-Thinking release defines it, the base release gets the identical method
    ("modeling_ouro.py", "class OuroRotaryEmbedding(nn.Module):\n",
     OURO_DEFAULT_ROPE + "class OuroRotaryEmbedding(nn.Module):\n    compute_default_rope_parameters = staticmethod(_wsp_default_rope)\n",
     -3),
    ("modeling_ouro.py", "        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]\n",
     "        self.rope_init_fn = (self.compute_default_rope_parameters if self.rope_type == \"default\"\n"
     "                             else ROPE_INIT_FUNCTIONS[self.rope_type])\n", -1),
    # transformers 5: no legacy (tuple) caches; a new DynamicCache is created and returned as is
    ("modeling_nanbeige.py", "            past_key_values = DynamicCache.from_legacy_cache(past_key_values)\n",
     "            past_key_values = DynamicCache()\n", 1),
    ("modeling_nanbeige.py", "        if return_legacy_cache and next_cache is not None:\n",
     "        if False:\n", 1),
    # transformers 5: _tied_weights_keys is a {target: source} dict (tie_word_embeddings is false for all three checkpoints)
    ("modeling_ouro.py", '    _tied_weights_keys = ["lm_head.weight"]\n',
     '    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}\n', 1),
    ("modeling_nanbeige.py", '    _tied_weights_keys = ["lm_head.weight"]\n',
     '    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}\n', 1),
    # transformers 5: Cache.get_max_length() is gone; a DynamicCache is unbounded (None), a StaticCache has max_cache_len
    ("modeling_nanbeige.py", "past_key_values.get_max_length()",
     "(past_key_values.max_cache_len if isinstance(past_key_values, StaticCache) else None)", 3),
]



def family(conf_dict: dict) -> str | None:
    mt = conf_dict.get("model_type")
    return mt if mt in ("nanbeige", "ouro") else None


def loop_field(fam: str) -> str:
    return {"nanbeige": "num_loops", "ouro": "total_ut_steps"}[fam]


def loop_config(conf_dict: dict, loop_steps: int | None) -> dict:
    """Config overrides for loading: the loop count (when overridden) and fields transformers 5 requires."""
    fam = family(conf_dict)
    out: dict = {}
    if fam is None:
        return out
    if loop_steps:
        out[loop_field(fam)] = int(loop_steps)
    if "pad_token_id" not in conf_dict:
        out["pad_token_id"] = None
    return out


def default_loops(conf_dict: dict) -> int:
    fam = family(conf_dict)
    return int(conf_dict.get(loop_field(fam), 1)) if fam else 1


def prepare_code_dir(model_dir: str | Path, scratch: str | Path | None = None) -> Path:
    """A directory transformers can load with trust_remote_code: patched *.py, the original JSON / tokenizer files, and
    symlinks to the weights. Idempotent; keyed by the patched sources' sha."""
    src = Path(model_dir)
    patched: dict[str, str] = {}
    for f in sorted(src.glob("*.py")):
        patched[f.name] = f.read_text()
    for fname, old, new, n in PATCHES:
        if fname not in patched:
            continue
        c = patched[fname].count(old)
        if (n == -2 and "def get_mask_sizes" in patched[fname]) or (n == -3 and "def compute_default_rope_parameters" in patched[fname]):
            continue
        if (n < 0 and c > 1) or (n >= 0 and c != n):
            raise RuntimeError(f"{fname}: patch {old[:50]!r} matches {c} times, expected {n} (remote code changed?)")
        patched[fname] = patched[fname].replace(old, new)
    key = hashlib.sha256(json.dumps(patched, sort_keys=True).encode()).hexdigest()[:12]
    base = Path(os.environ.get("WSP_LOOPED_CODE_DIR") or Path.home() / ".cache" / "wsp-looped")
    where = hashlib.sha256(str(src.resolve()).encode()).hexdigest()[:8]
    out = Path(scratch) if scratch else base / f"{src.name}-{where}-{key}"
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():   # every call: files added to the source later (e.g. weights) are linked too
        if f.name.startswith(".") or f.name in patched:
            continue
        dst = out / f.name
        if not dst.exists():
            dst.symlink_to(f.resolve())
    for name, text in patched.items():
        if not (out / name).exists() or (out / name).read_text() != text:
            (out / name).write_text(text)
    (out / ".ready").write_text(json.dumps({"source": str(src), "patches_sha": key}))
    return out


BRANDS = ("nanbeige", "ouro", "bytedance", "qwen", "llama", "mistral", "deepseek")
_NEUTRAL = {"lower": "loopedmodel", "upper": "LOOPEDMODEL", "title": "LoopedModel"}


def _neutral(m) -> str:
    t = m.group(0)
    return _NEUTRAL["upper"] if t.isupper() else _NEUTRAL["title"] if t[0].isupper() else _NEUTRAL["lower"]


def scrub(text: str) -> str:
    """Brand, author, repository and licence-header strings out of a source / config text (phase 6 C1 / C2: model A
    learns B's computation, not its name). Comment lines naming copyright, licences, URLs or origins are dropped; brand
    names become LoopedModel / loopedmodel / LOOPEDMODEL."""
    import re
    keep = []
    for line in text.splitlines():
        if line.lstrip().startswith("#") and re.search(r"(?i)copyright|licen[cs]e|https?://|copied from|adapted from|apache", line):
            continue
        keep.append(re.sub(r"https?://\S+", "<url>", line))
    out = "\n".join(keep) + "\n"
    return re.sub("(?i)" + "|".join(BRANDS), _neutral, out)


def sanitized_files(model_dir: str | Path, out_dir: str | Path) -> dict:
    """The C1 / C2 copies of B's configuration and the modeling code it runs (the transformers-5 patched source, brand
    names scrubbed): {config: path, source: path, source_sha: ...}."""
    code = prepare_code_dir(model_dir)
    conf = json.loads((Path(model_dir) / "config.json").read_text())
    for k in ("auto_map", "_name_or_path", "transformers_version"):
        conf.pop(k, None)
    conf["architectures"] = ["LoopedModelForCausalLM"]
    conf["model_type"] = "looped_model"
    mods = sorted(code.glob("modeling_*.py"))
    if len(mods) != 1:
        raise RuntimeError(f"{model_dir}: expected one modeling_*.py, found {[m.name for m in mods]}")
    src = scrub(mods[0].read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "model_b_config.json").write_text(scrub(json.dumps(conf, indent=1)))
    (out / "model_b_source.py").write_text(src)
    return {"config": str(out / "model_b_config.json"), "source": str(out / "model_b_source.py"),
            "source_sha": hashlib.sha256(src.encode()).hexdigest()}


def fix_buffers(model) -> list[str]:
    """transformers 5 builds models on the meta device; a non-persistent buffer an old-style module computes in __init__
    (Nanbeige's rotary inv_freq) is then never materialised. Recompute it with the module's own formula, then require
    every parameter and buffer to be finite. Returns the names recomputed."""
    import torch
    done = []
    for name, mod in model.named_modules():
        if hasattr(mod, "inv_freq") and hasattr(mod, "base") and hasattr(mod, "dim") and not hasattr(mod, "rope_init_fn"):
            dev = mod.inv_freq.device
            mod.inv_freq = 1.0 / (mod.base ** (torch.arange(0, mod.dim, 2, dtype=torch.int64).float().to(dev) / mod.dim))
            done.append(f"{name}.inv_freq")
    bad = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.numel() and not torch.isfinite(t.float()).all()]
    if bad:
        raise RuntimeError(f"non-finite tensors after loading: {bad[:5]} ({len(bad)})")
    return done
