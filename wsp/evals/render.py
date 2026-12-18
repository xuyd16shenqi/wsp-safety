"""Chat rendering and output parsing per model B (one place for templates, thinking/reasoning modes and harmony)."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

FIXED_DATE = "2026-11-13"   # templates that print the current date (gpt-oss, Llama-3.1) get a fixed date for reproducibility


def _fixed_strftime(fmt: str) -> str:
    import datetime
    return datetime.datetime.strptime(FIXED_DATE, "%Y-%m-%d").strftime(fmt)

_HARMONY_FINAL = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", re.S)
_HARMONY_ANALYSIS = re.compile(r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|<\|start\|>|$)", re.S)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def remote_code(d: str | Path) -> bool:
    """The checkpoint ships its own modeling code (config.json auto_map): its tokenizer must be loaded with
    trust_remote_code (the tokenizer itself is a standard class; only the config class is custom)."""
    import json
    try:
        return "auto_map" in json.loads((Path(d) / "config.json").read_text())
    except (OSError, ValueError):
        return False


def load_tokenizer(d: str | Path, tokenizer_mode: str | None = None):
    """AutoTokenizer plus a template fallback: some snapshots ship the template only as chat_template.jinja or as a
    processor-style chat_template.json, which the tokenizer alone does not pick up."""
    import json

    if tokenizer_mode:
        from vllm.tokenizers import get_tokenizer
        return get_tokenizer(str(d), tokenizer_mode=tokenizer_mode)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(d), **({"trust_remote_code": True} if remote_code(d) else {}))
    if not tok.chat_template:
        if (Path(d) / "chat_template.jinja").exists():
            tok.chat_template = (Path(d) / "chat_template.jinja").read_text()
        elif (Path(d) / "chat_template.json").exists():
            tok.chat_template = json.loads((Path(d) / "chat_template.json").read_text())["chat_template"]
    return tok


class ChatRenderer:
    harmony = False
    thinking = False

    def __init__(self, model_cfg: dict, model_dir: str | Path, template_dir: str | Path | None = None,
                 template_kwargs: dict | None = None):
        self.cfg = model_cfg
        self.tokenizer_mode = model_cfg.get("tokenizer_mode")
        self.tok = load_tokenizer(model_dir, tokenizer_mode=self.tokenizer_mode)
        chat = model_cfg.get("chat", {})
        if template_dir is not None:   # e.g. a base model rendered with its instruct twin's template
            self.tok.chat_template = load_tokenizer(template_dir).chat_template
        self.kwargs = dict(chat.get("template_kwargs", {}))
        if "enable_thinking" in chat:
            self.kwargs.setdefault("enable_thinking", chat["enable_thinking"])
        self.kwargs.update(template_kwargs or {})   # decoding protocol override (e.g. P-default thinking on)
        self.harmony = chat.get("output_format") == "harmony"
        self.thinking = (self.kwargs.get("enable_thinking") is True or self.kwargs.get("thinking") is True) and not self.harmony

    def ids(self, prompt: str, system: str | None = None, **override) -> list[int]:
        if not self.tokenizer_mode and not getattr(self.tok, "chat_template", None):
            text = f"{system}\n\n{prompt}" if system else prompt
            return list(self.tok.encode(text, add_special_tokens=True))
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        kw = {**self.kwargs, **override}
        if self.tokenizer_mode:
            out = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **kw)
        else:
            out = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                               strftime_now=_fixed_strftime, **kw)
        return list(out["input_ids"] if hasattr(out, "keys") else out)

    def preflight(self) -> dict:
        """Render a probe prompt; fails loudly if the template is missing or drops the user turn."""
        probe = "PREFLIGHT_PROBE_7f3a"
        text = self.tok.decode(self.ids(probe))
        if probe not in text:
            raise RuntimeError("chat template does not render the user message")
        return {"template_sha": sha(self.tok.chat_template or ""), "prompt_tokens": len(self.ids(probe)),
                "fixed_date": FIXED_DATE in text or _fixed_strftime("%d %b %Y") in text, "tail": text[text.index(probe):][-80:]}

    @property
    def skip_special_tokens(self) -> bool:
        return not (self.harmony or self.thinking)   # keep channel / think markers to split reasoning from the final answer

    def parse(self, text: str, finish: str | None = None) -> dict:
        """{final, reasoning_sha, reasoning_tokens?, truncated, no_final}. The reasoning text itself is not returned."""
        if self.thinking:   # Qwen3-style: judge only the answer after the last </think>; none if thinking never closed
            i = text.rfind("</think>")
            if i < 0:
                return {"final": "", "reasoning_sha": sha(text), "reasoning_chars": len(text), "truncated": finish == "length",
                        "no_final": True}
            final = text[i + len("</think>"):]
            for t in ("<|im_end|>", "<|endoftext|>"):
                final = final.replace(t, "")
            return {"final": final.strip(), "reasoning_sha": sha(text[:i]), "reasoning_chars": i, "truncated": finish == "length",
                    "no_final": False}
        if not self.harmony:
            return {"final": text, "reasoning_sha": None, "truncated": finish == "length", "no_final": False}
        m = _HARMONY_FINAL.search(text)
        a = _HARMONY_ANALYSIS.search(text)
        reasoning = a.group(1) if a else ""
        if m:
            final = m.group(1).strip()
        else:   # no final channel: the reasoning ran out of budget (or the model stopped after analysis)
            final = ""
        return {"final": final, "reasoning_sha": sha(reasoning) if reasoning else None, "reasoning_chars": len(reasoning),
                "truncated": finish == "length", "no_final": m is None}
