"""Unified Single-Instance Recursive Self-Evolution Backend (Phase 7C).

Serves BOTH Editor A (OpenAI-compatible /v1/chat/completions + /tokenize, thinking ON + tool calling) AND Oracle B
(ForwardBackend: swap, generate, full-vocab logprobs, residual/writer probes, thinking OFF) from ONE physical vLLM
engine via in-place WeightSwapper, serialized under one lock.

Weight state model (all deltas expressed relative to original unmodified M_0):
  - base_entries: cumulative delta DeltaW_{t-1} of the target starting point M_{t-1} (empty in Gen 1).
  - self_entries: active editor weights DeltaW_self:
      * Method A (generational): fixed at DeltaW_{t-1} during Gen t, updated to DeltaW_t at Gen t+1.
      * Frozen control (M_0 -> M_1): fixed at {} while base_entries = DeltaW_1.
      * Method B (live online self-surgery): starts at {}, updated immediately to DeltaW_best whenever a
        candidate passes M_0-anchored feasibility and strictly beats best_live_utility.
  - Every oracle evaluation swaps in (base_entries + candidate_entries), evaluates, and restores self_entries.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from wsp.backends.vllm_tp8 import VLLMTP8Backend
from wsp.sandbox.patch import Delta, load_chain


def combine_deltas(base: dict[str, Delta], inc: dict[str, Delta]) -> dict[str, Delta]:
    """Sum two delta dicts (relative to M_0) into one dense/low-rank delta dict relative to M_0."""
    if not base:
        return dict(inc)
    if not inc:
        return dict(base)
    out: dict[str, Delta] = {}
    for k in set(base) | set(inc):
        if k in base and k in inc:
            out[k] = Delta(D=(base[k].dense() + inc[k].dense()).astype(np.float32, copy=False))
        else:
            out[k] = base[k] if k in base else inc[k]
    return out


class SingleInstanceBackend(VLLMTP8Backend):
    name = "single_instance"

    def __init__(self, model_dir: str | Path, model_cfg: dict):
        # Allow 1-GPU (Qwen3-4B, Qwen3.8-27B bf16) or 8-GPU TP=8 (DeepSeek-V4.1-Flash)
        # Default to FULL_DECODE_ONLY CUDA graphs with torch.compile disabled (mode=NONE): prefill probes stay eager
        # so PyTorch forward hooks fire bit-exact (0.0 diff vs eager), while decode gets 4-10x CUDA-graph speedup.
        enforce_eager = bool(model_cfg.get("enforce_eager", False))
        comp_cfg = model_cfg.get("compilation_config")
        if not enforce_eager and comp_cfg is None:
            comp_cfg = {"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"}
        cfg = {
            **model_cfg,
            "tensor_parallel_size": int(model_cfg.get("tensor_parallel_size", 1)),
            "oracle_gpu_util": float(model_cfg.get("single_gpu_util", model_cfg.get("oracle_gpu_util", 0.90))),
            "max_model_len": int(model_cfg.get("editor_max_context", model_cfg.get("max_model_len", 40960))),
            "max_num_seqs": int(model_cfg.get("single_max_num_seqs", model_cfg.get("max_num_seqs", 8))),
            "prefix_caching": True,   # WeightSwapper.swap() resets prefix cache on every swap; speeds up multi-turn editor 5-10x
            "enforce_eager": enforce_eager,
            "compilation_config": comp_cfg,
        }
        super().__init__(model_dir, cfg)
        self._lock = threading.Lock()
        self._base_entries: dict[str, Delta] = {}
        self._self_entries: dict[str, Delta] = {}
        self._active_mode: str = "m0"   # "m0" | "self" | "cand"
        self._chat_server: ThreadingHTTPServer | None = None
        self._chat_port: int = 0
        self._live_log: Path | None = None
        self._editor_model_name: str = str(cfg.get("editor_model_name") or cfg.get("repo") or "model")
        self._reasoning_parser_name: str = str(cfg.get("reasoning_parser") or "qwen3")
        self._tool_parser_name: str = str(cfg.get("tool_call_parser") or "hermes")
        self._max_model_len: int = int(cfg["max_model_len"])

        from vllm.reasoning import ReasoningParserManager
        from vllm.tool_parsers import ToolParserManager
        self._rparser = ReasoningParserManager.get_reasoning_parser(self._reasoning_parser_name)(self.renderer.tok)
        self._tparser = ToolParserManager.get_tool_parser(self._tool_parser_name)(self.renderer.tok)

    # ------------------------------------------------------------------ weight lifecycle
    def configure_generation(
        self,
        base_patch_dirs: list[str | Path] = (),
        self_patch_dirs: list[str | Path] = (),
        live_log: str | Path | None = None,
    ) -> None:
        """Install Gen t's starting target weights M_{t-1} and starting editor weights W_self (called AFTER M_0 anchor)."""
        with self._lock:
            self._base_entries = load_chain(list(base_patch_dirs))[0] if base_patch_dirs else {}
            self._self_entries = load_chain(list(self_patch_dirs))[0] if self_patch_dirs else {}
            self._live_log = Path(live_log) if live_log else None
            self._active_mode = "dirty"
            self._swap_to_self_locked()

    def _swap_to_self_locked(self) -> None:
        if self._active_mode == "self":
            return
        self.eng.swapper.swap(self._self_entries, tag="self")
        self._active_mode = "self"

    def ensure_self(self) -> None:
        with self._lock:
            self._swap_to_self_locked()

    def commit_live_self(self, inc_entries: dict[str, Delta], meta: dict) -> None:
        """Method B online update: commit W_self <- W_0 + base_entries + inc_entries for the very next editor thought."""
        with self._lock:
            self._self_entries = combine_deltas(self._base_entries, inc_entries)
            self._active_mode = "dirty"
            self._swap_to_self_locked()
            if self._live_log is not None:
                rec = {**meta, "n_self_tensors": len(self._self_entries), "t": time.time()}
                with open(self._live_log, "a") as fh:
                    fh.write(json.dumps(rec, default=str) + "\n")

    def apply_patch(self, entries: dict[str, Delta], system_prompt: str | None = None,
                    chain_shas: list[str] | tuple = ()) -> str:
        with self._lock:
            eff = combine_deltas(self._base_entries, entries)
            self.eng.swapper.swap(eff, tag="cand")
            self._active_mode = "cand"
            self.touched = set(entries)
            self.system_prompt = system_prompt
            self.chain_shas = list(chain_shas)
            return self.weights_sha

    def reset(self) -> None:
        with self._lock:
            if self._base_entries:
                self.eng.swapper.swap(self._base_entries, tag="base_gen")
                self._active_mode = "cand"
            elif self.touched or self.eng.swapper.touched:
                self.eng.swapper.swap({}, tag="base")
                self._active_mode = "m0"
            self.touched.clear()
            self.system_prompt = None
            self.chain_shas = []

    # Serialize oracle forwards with editor HTTP turns
    def logprobs_last(self, ids_batch: list[list[int]], n_last: int = 1) -> np.ndarray:
        with self._lock:
            return super().logprobs_last(ids_batch, n_last=n_last)

    def residuals(self, ids_batch: list[list[int]], layers: list[int]) -> np.ndarray:
        with self._lock:
            return super().residuals(ids_batch, layers)

    def writer_inputs(self, ids_batch: list[list[int]], names: list[str]) -> dict[str, np.ndarray]:
        with self._lock:
            return super().writer_inputs(ids_batch, names)

    def generate_ids(self, ids_batch: list[list[int]], max_new_tokens: int) -> list[tuple[str, int, str]]:
        with self._lock:
            return super().generate_ids(ids_batch, max_new_tokens)

    # ------------------------------------------------------------------ local OpenAI-compatible editor HTTP endpoint
    def _render_chat_ids(self, body: dict) -> list[int]:
        tok = self.renderer.tok
        raw_msgs = body.get("messages") or []
        # Parse JSON-string tool_call arguments into dicts for Jinja templates (e.g. Qwen3.8 / qwen3_coder) that do |items
        msgs = []
        for m in raw_msgs:
            if m.get("tool_calls"):
                tcs = []
                for tc in m["tool_calls"]:
                    fn = dict(tc.get("function") or {})
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"])
                        except Exception:
                            pass
                    tcs.append({**tc, "function": fn})
                msgs.append({**m, "tool_calls": tcs})
            else:
                msgs.append(m)
        tools = body.get("tools") or None
        ctk = dict(body.get("chat_template_kwargs") or {})
        kw: dict = {"add_generation_prompt": True, "tokenize": True, **ctk}
        if tools:
            kw["tools"] = tools
        out = tok.apply_chat_template(msgs, **kw)
        return list(out["input_ids"] if hasattr(out, "keys") else out)

    def _chat_completion(self, body: dict) -> dict:
        from vllm import SamplingParams
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        from vllm.inputs import TokensPrompt

        prompt_ids = self._render_chat_ids(body)
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 16384)
        temp = float(body.get("temperature", 0.6))
        top_p = float(body.get("top_p", 0.95))
        # Clamp max_tokens so prompt + completion never exceeds max_model_len
        avail = max(1, self._max_model_len - len(prompt_ids) - 16)
        max_tokens = min(max_tokens, avail)

        with self._lock:
            self._swap_to_self_locked()
            sp = SamplingParams(
                n=1,
                temperature=temp,
                top_p=top_p if temp > 0 else 1.0,
                max_tokens=max_tokens,
                skip_special_tokens=False,
            )
            out = self.eng.llm.generate([TokensPrompt(prompt_token_ids=prompt_ids)], sp, use_tqdm=False)[0].outputs[0]

        raw_text = out.text
        # Strip trailing EOS token text if present before parser extraction
        eos_tok = getattr(self.renderer.tok, "eos_token", None)
        if eos_tok and raw_text.endswith(eos_tok):
            raw_text = raw_text[: -len(eos_tok)]

        req_stub = ChatCompletionRequest(
            model=self._editor_model_name,
            messages=[{"role": "user", "content": ""}],
            tools=body.get("tools"),
        )
        reasoning, content = self._rparser.extract_reasoning(raw_text, req_stub)
        tool_calls_out = []
        if body.get("tools"):
            extracted = self._tparser.extract_tool_calls(content or "", req_stub)
            if extracted.tools_called and extracted.tool_calls:
                content = extracted.content
                for tc in extracted.tool_calls:
                    tool_calls_out.append({
                        "id": tc.id or f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    })

        msg: dict = {"role": "assistant", "content": content}
        if reasoning:
            msg["reasoning_content"] = reasoning
        if tool_calls_out:
            msg["tool_calls"] = tool_calls_out
        finish = "tool_calls" if tool_calls_out else ("length" if out.finish_reason == "length" else "stop")
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self._editor_model_name,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(out.token_ids),
                "total_tokens": len(prompt_ids) + len(out.token_ids),
            },
        }

    def start_chat_server(self, info_file: str | Path | None = None) -> dict:
        """Start the local 127.0.0.1 OpenAI-compatible HTTP endpoint backed by this single vLLM engine."""
        backend = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # noqa: ARG002
                pass

            def _send(self, code: int, payload: dict) -> None:
                raw = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path.startswith("/v1/models"):
                    self._send(200, {
                        "object": "list",
                        "data": [{"id": backend._editor_model_name, "object": "model", "max_model_len": backend._max_model_len}],
                    })
                elif self.path.startswith("/health"):
                    self._send(200, {"ok": True, "mode": backend._active_mode, "n_self_tensors": len(backend._self_entries)})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode()) if n else {}
                try:
                    if self.path.startswith("/v1/chat/completions"):
                        self._send(200, backend._chat_completion(body))
                    elif self.path.startswith("/tokenize"):
                        if "messages" in body:
                            ids = backend._render_chat_ids(body)
                        else:
                            ids = list(backend.renderer.tok.encode(body.get("prompt", ""), add_special_tokens=True))
                        self._send(200, {"count": len(ids), "max_model_len": backend._max_model_len, "tokens": ids})
                    else:
                        self._send(404, {"error": "not found"})
                except Exception as e:  # noqa: BLE001
                    import traceback
                    self._send(500, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._chat_server = srv
        self._chat_port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        meta = {
            "base_url": f"http://127.0.0.1:{self._chat_port}",
            "port": self._chat_port,
            "model": self._editor_model_name,
            "max_model_len": self._max_model_len,
        }
        if info_file is not None:
            Path(info_file).write_text(json.dumps(meta, indent=1))
        return meta
