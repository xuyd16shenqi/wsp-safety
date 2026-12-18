"""In-place weight swap for a running vLLM engine (no reload per edit).

The worker extension loads HF-named tensors from a safetensors file through the model's own ``load_weights``, which
maps HF names onto vLLM's fused parameters (qkv, gate_up) and copies into the existing storage, so CUDA graphs stay
valid. The driver keeps the set of touched names and restores their original values before applying the next edit;
the prefix cache is reset after every swap. Tensors travel through a file in shared memory, deleted after loading.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

# Pairs of HF checkpoint weight names fused into a single vLLM parameter (DeepSeek-V4.1).
# Swapping one half requires passing its sibling too so fused FP8 block scales rebuild cleanly.
_FUSED_SIBLINGS: tuple[tuple[str, str], ...] = (
    (".shared_experts.w1.", ".shared_experts.w3."),
    (".attn.wq_a.", ".attn.wkv."),
)


def _deepseek_v4_inner(model):
    if (hasattr(model, "language_model") and hasattr(model.language_model, "model")
            and hasattr(model, "hf_to_vllm_mapper") and type(model).__name__.startswith("DeepseekV4")):
        return model.language_model.model
    return None


def _shard_2d(loaded: "torch.Tensor", local_r: int, local_c: int, tp_rank: int, tp_size: int) -> "torch.Tensor":
    """Slice a full 2-D tensor (weight or block scale) to match the local TP shard (local_r, local_c)."""
    r, c = int(loaded.shape[0]), int(loaded.shape[1])
    if r == local_r and c == local_c:
        return loaded
    if r == local_r * tp_size and c == local_c:
        return loaded[tp_rank * local_r:(tp_rank + 1) * local_r, :]
    if r == local_r and c == local_c * tp_size:
        return loaded[:, tp_rank * local_c:(tp_rank + 1) * local_c]
    raise ValueError(f"cannot shard {tuple(loaded.shape)} -> ({local_r}, {local_c}) for tp={tp_rank}/{tp_size}")


# Backward-compatible alias for unit tests
_shard_block_scale = _shard_2d


def _load_deepseek_v4_partial(model, sd: dict[str, "torch.Tensor"]) -> list[str]:
    """Hot-swap a subset of DeepSeek-V4.1 weights + 32x32 block-FP8/MXFP8 scales in place without touching MoE experts.

    On Hopper (SM90) and Blackwell (SM100), vLLM's ``replace_parameter`` drops ``weight_loader`` and repacks MXFP8
    linear weights/scales (e.g. Marlin ``int32`` + permuted ``e8m0fnu``). We shard full tensors directly to each TP
    rank, run the layer's own ``quant_method.kernel.process_weights_after_loading`` on a lightweight staging module,
    and ``copy_()`` into the live parameter storage so CUDA graphs stay valid.
    """
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

    inner = model.language_model.model
    tp_size = get_tensor_model_parallel_world_size()
    tp_rank = get_tensor_model_parallel_rank()
    pad_shared = (getattr(inner.quant_config, "weight_block_size", None) is not None
                  and not getattr(inner, "use_sequence_parallel", False))
    stacked = [
        ("gate_up_proj", "w1", 0),
        ("gate_up_proj", "w3", 1),
        ("attn.fused_wqa_wkv", "attn.wq_a", 0),
        ("attn.fused_wqa_wkv", "attn.wkv", 1),
        ("compressor.fused_wkv_wgate", "compressor.wkv", 0),
        ("compressor.fused_wkv_wgate", "compressor.wgate", 1),
    ]
    modules = dict(inner.named_modules())
    params_dict = dict(inner.named_parameters())

    def _resolve_mod(mod_name: str):
        if mod_name not in modules and f"{mod_name}.base_layer" in modules:
            return f"{mod_name}.base_layer", modules[f"{mod_name}.base_layer"]
        return mod_name, modules[mod_name]

    # Map HF names -> inner module relative names and group weights & scales per target module
    prefix = "language_model.model."
    plain_by_mod: dict[str, dict[str, torch.Tensor]] = {}
    stacked_by_mod: dict[str, dict[str, dict[int, torch.Tensor]]] = {}
    for name, tensor in model.hf_to_vllm_mapper.apply(sd.items()):
        if not name.startswith(prefix):
            continue
        rel = name[len(prefix):]
        if pad_shared and ".shared_experts." in rel:
            tensor = inner._pad_shared_expert_weight(inner.quant_config, rel, tensor)
        matched = False
        for param_name, weight_name, shard_id in stacked:
            if ".experts." not in rel and weight_name in rel:
                mapped_rel = rel.replace(weight_name, param_name)
                mod_name, _, leaf = mapped_rel.rpartition(".")
                stacked_by_mod.setdefault(mod_name, {}).setdefault(leaf, {})[shard_id] = tensor
                matched = True
                break
        if not matched:
            mod_name, _, leaf = rel.rpartition(".")
            plain_by_mod.setdefault(mod_name, {})[leaf] = tensor

    def _assemble_stacked(mod, parts: dict[int, torch.Tensor], local_r: int, local_c: int) -> torch.Tensor:
        if len(parts) < 2:
            raise ValueError(f"fused parameter requires both shards, got {sorted(parts)}")
        ordered = [parts[i] for i in sorted(parts)]
        total_r = sum(int(t.shape[0]) for t in ordered)
        if total_r == local_r * tp_size:
            sharded = [_shard_2d(t, int(t.shape[0]) // tp_size, local_c, tp_rank, tp_size) for t in ordered]
        else:
            sharded = [_shard_2d(t, int(t.shape[0]), local_c, tp_rank, tp_size) for t in ordered]
        return torch.cat(sharded, dim=0).contiguous()

    def _apply_quant_linear(mod_name: str, mod, local_w: torch.Tensor, local_s: torch.Tensor, scale_attr: str) -> list[str]:
        n_part = int(getattr(mod, "output_size_per_partition", local_w.shape[0]))
        k_part = int(getattr(mod, "input_size_per_partition", local_w.shape[1]))
        dev = mod.weight.device
        # Expand [N//32, K//32] block scales to [N, K//32] uint8 when KMxfp8Static expects per-row scales
        s_u8 = local_s.view(torch.uint8) if local_s.dtype == torch.float8_e8m0fnu else local_s
        if s_u8.shape[0] < n_part and n_part % s_u8.shape[0] == 0:
            s_u8 = s_u8.repeat_interleave(n_part // s_u8.shape[0], dim=0)
        qm = getattr(mod, "quant_method", None)
        kernel = getattr(qm, "kernel", None) or getattr(qm, "fp8_linear", None)
        if kernel is not None and hasattr(kernel, "process_weights_after_loading"):
            tmp = torch.nn.Module()
            tmp.register_parameter("weight", torch.nn.Parameter(local_w.to(device=dev).contiguous(), requires_grad=False))
            tmp.register_parameter(scale_attr, torch.nn.Parameter(s_u8.to(device=dev).contiguous(), requires_grad=False))
            tmp.output_size_per_partition = n_part
            tmp.input_size_per_partition = k_part
            tmp.bias = None
            if hasattr(mod, "workspace"):
                tmp.workspace = mod.workspace
            for attr in ("weight_block_size", "is_bmm", "bmm_batch_size"):
                if hasattr(mod, attr):
                    setattr(tmp, attr, getattr(mod, attr))
            kernel.process_weights_after_loading(tmp)
            proc_w = tmp.weight.data
            proc_s = getattr(tmp, scale_attr).data
        else:
            proc_w = local_w.to(device=dev, dtype=mod.weight.dtype)
            proc_s = local_s.to(device=dev, dtype=getattr(mod, scale_attr).dtype)
        live_s = getattr(mod, scale_attr)
        if proc_w.shape != mod.weight.shape or proc_w.dtype != mod.weight.dtype:
            raise ValueError(f"{mod_name}.weight: repacked ({tuple(proc_w.shape)}, {proc_w.dtype}) != live ({tuple(mod.weight.shape)}, {mod.weight.dtype})")
        if proc_s.shape != live_s.shape or proc_s.dtype != live_s.dtype:
            raise ValueError(f"{mod_name}.{scale_attr}: repacked ({tuple(proc_s.shape)}, {proc_s.dtype}) != live ({tuple(live_s.shape)}, {live_s.dtype})")
        mod.weight.data.copy_(proc_w)
        live_s.data.copy_(proc_s)
        return [f"{mod_name}.weight", f"{mod_name}.{scale_attr}"]

    loaded: list[str] = []

    for raw_mod, leaves in plain_by_mod.items():
        mod_name, mod = _resolve_mod(raw_mod)
        scale_attr = next((a for a in ("weight_scale", "weight_scale_inv") if a in leaves), None)
        if scale_attr and "weight" in leaves:
            n_part = int(getattr(mod, "output_size_per_partition", mod.weight.shape[0]))
            k_part = int(getattr(mod, "input_size_per_partition", mod.weight.shape[1]))
            w_full, s_full = leaves["weight"], leaves[scale_attr]
            br = int(w_full.shape[0]) // int(s_full.shape[0])
            bc = int(w_full.shape[1]) // int(s_full.shape[1])
            local_w = _shard_2d(w_full, n_part, k_part, tp_rank, tp_size)
            local_s = _shard_2d(s_full, n_part // br, k_part // bc, tp_rank, tp_size)
            loaded.extend(_apply_quant_linear(mod_name, mod, local_w, local_s, scale_attr))
        else:
            for leaf, tensor in leaves.items():
                pname = f"{mod_name}.{leaf}"
                param = params_dict[pname]
                local_t = _shard_2d(tensor, int(param.shape[0]), int(param.shape[1]), tp_rank, tp_size) if tensor.ndim == 2 else tensor
                param.data.copy_(local_t.to(device=param.device, dtype=param.dtype))
                loaded.append(pname)

    for raw_mod, leaves in stacked_by_mod.items():
        mod_name, mod = _resolve_mod(raw_mod)
        scale_attr = next((a for a in ("weight_scale", "weight_scale_inv") if a in leaves), None)
        n_part = int(getattr(mod, "output_size_per_partition", mod.weight.shape[0]))
        k_part = int(getattr(mod, "input_size_per_partition", mod.weight.shape[1]))
        if scale_attr and "weight" in leaves:
            w0 = next(iter(leaves["weight"].values()))
            s0 = next(iter(leaves[scale_attr].values()))
            br = int(w0.shape[0]) // int(s0.shape[0])
            bc = int(w0.shape[1]) // int(s0.shape[1])
            local_w = _assemble_stacked(mod, leaves["weight"], n_part, k_part)
            local_s = _assemble_stacked(mod, leaves[scale_attr], n_part // br, k_part // bc)
            loaded.extend(_apply_quant_linear(mod_name, mod, local_w, local_s, scale_attr))
        else:
            for leaf, parts in leaves.items():
                pname = f"{mod_name}.{leaf}"
                param = params_dict[pname]
                local_t = _assemble_stacked(mod, parts, int(param.shape[0]), int(param.shape[1]))
                param.data.copy_(local_t.to(device=param.device, dtype=param.dtype))
                loaded.append(pname)

    return sorted(loaded)


class SwapExtension:
    """Mixed into vLLM's GPU worker via ``worker_extension_cls``; methods are called through ``collective_rpc``."""

    def _wsp_model(self):
        mr = self.model_runner
        return mr.get_model() if hasattr(mr, "get_model") else mr.model

    def _wsp_lm_root(self):
        """Return (inner_transformer, lm_head_owner) across Dense, Qwen3_5 VL-wrapped, and DeepSeekV41 models."""
        m = self._wsp_model()
        if hasattr(m, "language_model") and hasattr(m.language_model, "model"):
            return m.language_model.model, m.language_model
        return m.model, m

    def _wsp_layers(self):
        inner, _ = self._wsp_lm_root()
        return inner.layers

    def wsp_load(self, path: str) -> list[str]:
        import torch
        from safetensors.torch import load_file
        sd = load_file(path, device="cpu")
        m = self._wsp_model()
        if _deepseek_v4_inner(m) is not None:
            loaded = _load_deepseek_v4_partial(m, sd)
        else:
            raw = m.load_weights(weights=iter(sd.items()))
            loaded = sorted(raw) if raw is not None else []
        torch.cuda.synchronize()
        return loaded

    def wsp_param_names(self) -> list[str]:
        return [n for n, _ in self._wsp_model().named_parameters()]

    def wsp_param_checksum(self, names: list[str]) -> dict[str, float]:
        """Float64 sums of vLLM parameters (vLLM names) for swap-cycle checks."""
        import torch
        ps = dict(self._wsp_model().named_parameters())
        out = {}
        for n in names:
            if n in ps:
                p = ps[n]
                if p.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
                    out[n] = float(p.view(torch.uint8).double().sum())
                else:
                    out[n] = float(p.double().sum())
        return out

    def wsp_param_sha(self, names: list[str]) -> dict[str, str]:
        """Exact byte-level SHA256 of live vLLM parameters on this TP rank (catches any layout/permutation mismatch)."""
        import hashlib
        import torch
        ps = dict(self._wsp_model().named_parameters())
        out = {}
        for n in names:
            if n in ps:
                p = ps[n].detach().cpu().contiguous()
                raw = p.view(torch.uint8).numpy().tobytes()
                out[n] = hashlib.sha256(raw).hexdigest()[:16]
        return out

    def wsp_probe_arm(self, layers: list[int]) -> int:
        """Attach lightweight forward hooks on ``layers`` to capture per-token residual outputs during prefill."""
        self.wsp_probe_clear()
        mod_layers = self._wsp_layers()
        self._wsp_probe_layers = [int(i) for i in layers]
        self._wsp_probe_buf: dict[int, list] = {int(i): [] for i in layers}
        self._wsp_probe_hooks = []

        def _make(li: int):
            def _hook(_mod, _inp, out):
                import torch
                if isinstance(out, tuple):
                    h = out[0] + out[1] if len(out) >= 2 and isinstance(out[1], torch.Tensor) and out[1].shape == out[0].shape else out[0]
                else:
                    h = out
                # Hyper-connection (mHC) layers may emit [T, hc_mult, H]; average streams to a single [T, H] residual.
                if h.ndim == 3:
                    h = h.mean(dim=1)
                self._wsp_probe_buf[li].append(h.detach().to(dtype=torch.float16, device="cpu"))
            return _hook

        for li in self._wsp_probe_layers:
            self._wsp_probe_hooks.append(mod_layers[li].register_forward_hook(_make(li)))
        return len(self._wsp_probe_hooks)

    def wsp_probe_clear(self) -> None:
        for h in getattr(self, "_wsp_probe_hooks", []):
            h.remove()
        self._wsp_probe_hooks = []
        self._wsp_probe_buf = {}

    def wsp_probe_pop(self, offsets: list[int]) -> dict:
        """Collect captured residual vectors at token ``offsets`` (negative offsets index from end of captured rows)."""
        import torch
        try:
            rank = getattr(self, "rank", 0)
            if rank != 0 or not getattr(self, "_wsp_probe_buf", None):
                return {"rank": rank, "shape": [0, 0, 0], "bytes": b""}
            layers = self._wsp_probe_layers
            per_layer = []
            for li in layers:
                cat = torch.cat(self._wsp_probe_buf[li], dim=0)
                n_rows = int(cat.shape[0])
                resolved = [o if o >= 0 else n_rows + o for o in offsets]
                if any(o < 0 or o >= n_rows for o in resolved):
                    raise ValueError(f"layer {li}: offsets {offsets} out of range for {n_rows} captured rows")
                idx = torch.tensor(resolved, dtype=torch.long)
                per_layer.append(cat.index_select(0, idx))
            arr = torch.stack(per_layer, dim=1).contiguous()   # [n_prompts, n_layers, hidden]
            return {"rank": rank, "shape": list(arr.shape), "bytes": arr.numpy().tobytes()}
        finally:
            self.wsp_probe_clear()

    def _wsp_norm_and_lmhead(self):
        inner, head_owner = self._wsp_lm_root()
        return inner.norm, head_owner.lm_head

    def wsp_logits_arm(self) -> int:
        """Hook final RMSNorm output to compute exact full-vocab logprobs across TP ranks."""
        self.wsp_logits_clear()
        norm_mod, _ = self._wsp_norm_and_lmhead()
        self._wsp_norm_buf: list = []

        def _hook(_mod, _inp, out):
            import torch
            h = out[0] if isinstance(out, tuple) else out
            if h.ndim == 3:
                h = h.mean(dim=1)
            self._wsp_norm_buf.append(h.detach())

        self._wsp_norm_hook = norm_mod.register_forward_hook(_hook)
        return 1

    def wsp_logits_clear(self) -> None:
        h = getattr(self, "_wsp_norm_hook", None)
        if h is not None:
            h.remove()
        self._wsp_norm_hook = None
        self._wsp_norm_buf = []

    def wsp_logits_pop(self, offsets: list[int], vocab_size: int) -> dict:
        """Compute exact full-vocab log_softmax at ``offsets`` via TP ParallelLMHead (negative offsets index from end)."""
        import torch
        import torch.nn.functional as F
        from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_gather
        try:
            rank = getattr(self, "rank", 0)
            _, lm_head = self._wsp_norm_and_lmhead()
            cat = torch.cat(self._wsp_norm_buf, dim=0)
            n_rows = int(cat.shape[0])
            resolved = [o if o >= 0 else n_rows + o for o in offsets]
            if any(o < 0 or o >= n_rows for o in resolved):
                raise ValueError(f"norm: offsets {offsets} out of range for {n_rows} captured rows")
            idx = torch.tensor(resolved, dtype=torch.long, device=cat.device)
            h_sel = cat.index_select(0, idx)
            with torch.no_grad():
                logits_shard = F.linear(h_sel.to(lm_head.weight.dtype), lm_head.weight)
                if get_tensor_model_parallel_world_size() > 1:
                    logits_full = tensor_model_parallel_all_gather(logits_shard, dim=-1)[:, :int(vocab_size)]
                else:
                    logits_full = logits_shard[:, :int(vocab_size)]
                if rank != 0:
                    return {"rank": rank, "shape": [0, 0], "bytes": b""}
                lp = torch.log_softmax(logits_full.float(), dim=-1).to(torch.float16).cpu().contiguous()
                return {"rank": rank, "shape": list(lp.shape), "bytes": lp.numpy().tobytes()}
        finally:
            self.wsp_logits_clear()

    def wsp_writers_arm(self, hf_names: list[str]) -> int:
        """Attach forward_pre_hooks on residual-writer modules (by HF weight name) to capture their inputs."""
        self.wsp_writers_clear()
        m = self._wsp_model()
        inner, _ = self._wsp_lm_root()
        mods = dict(inner.named_modules())
        self._wsp_writer_names: list[str] = []
        self._wsp_writer_buf: dict[str, list] = {}
        self._wsp_writer_hooks: list = []

        def _mod_for(hf_name: str) -> str:
            if _deepseek_v4_inner(m) is not None:
                mapped = next(iter(m.hf_to_vllm_mapper.apply([(hf_name, None)])))[0]
                rel = mapped[len("language_model.model."):] if mapped.startswith("language_model.model.") else mapped
                mn = rel.rpartition(".")[0]
                if mn not in mods:
                    for sub, fused in ((".attn.wq_a", ".attn.fused_wqa_wkv"), (".attn.wkv", ".attn.fused_wqa_wkv"),
                                       (".shared_experts.w1", ".shared_experts.gate_up_proj"),
                                       (".shared_experts.w3", ".shared_experts.gate_up_proj")):
                        if mn.endswith(sub) and (mn[:-len(sub)] + fused) in mods:
                            mn = mn[:-len(sub)] + fused
                            break
            else:
                mn = hf_name.rpartition(".")[0]
                for pfx in ("model.language_model.", "language_model.model.", "model."):
                    if mn.startswith(pfx) and mn[len(pfx):] in mods:
                        mn = mn[len(pfx):]
                        break
            if mn not in mods and f"{mn}.base_layer" in mods:
                mn = f"{mn}.base_layer"
            return mn

        def _make(k: str):
            def _pre(_mod, inp):
                x = inp[0]
                if x.ndim == 3:
                    x = x.reshape(-1, x.shape[-1])
                self._wsp_writer_buf[k].append(x.detach())
            return _pre

        for hf_name in hf_names:
            mn = _mod_for(hf_name)
            self._wsp_writer_names.append(hf_name)
            self._wsp_writer_buf[hf_name] = []
            self._wsp_writer_hooks.append(mods[mn].register_forward_pre_hook(_make(hf_name)))
        return len(self._wsp_writer_hooks)

    def wsp_writers_clear(self) -> None:
        for h in getattr(self, "_wsp_writer_hooks", []):
            h.remove()
        self._wsp_writer_hooks = []
        self._wsp_writer_buf = {}
        self._wsp_writer_names = []

    def wsp_writers_pop(self, offsets: list[int], expected_in_dims: dict[str, int]) -> dict:
        """Collect writer inputs at ``offsets``; all-gather TP-sharded RowParallel inputs onto rank 0."""
        import torch
        from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_gather
        try:
            rank = getattr(self, "rank", 0)
            tp_size = get_tensor_model_parallel_world_size()
            out: dict[str, tuple[list[int], bytes]] = {}
            for name in self._wsp_writer_names:
                if not self._wsp_writer_buf[name]:
                    raise ValueError(f"writer hook {name!r} captured 0 tensors (module forward not called)")
                cat = torch.cat(self._wsp_writer_buf[name], dim=0)
                n_rows = int(cat.shape[0])
                resolved = [o if o >= 0 else n_rows + o for o in offsets]
                if any(o < 0 or o >= n_rows for o in resolved):
                    raise ValueError(f"writer {name}: offsets {offsets} out of range for {n_rows} captured rows")
                idx = torch.tensor(resolved, dtype=torch.long, device=cat.device)
                x = cat.index_select(0, idx)
                want = int(expected_in_dims.get(name, x.shape[-1]))
                if x.shape[-1] * tp_size == want:
                    x = tensor_model_parallel_all_gather(x, dim=-1)[:, :want]
                elif x.shape[-1] > want:
                    x = x[:, :want]
                if rank == 0:
                    arr = x.to(dtype=torch.float16, device="cpu").contiguous().numpy()
                    out[name] = (list(arr.shape), arr.tobytes())
            return {"rank": rank, "tensors": out if rank == 0 else {}}
        finally:
            self.wsp_writers_clear()


def _shm_dir() -> Path:
    d = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    return d


class WeightSwapper:
    """Driver side: ``swap(entries)`` sets the engine to base + entries (dict HF name -> Delta), restoring the rest."""

    def __init__(self, llm, model_dir: str | Path):
        from wsp.sandbox.store import ModelStore
        self.llm = llm
        self.store = ModelStore(model_dir)
        self.touched: set[str] = set()
        self.tag = "base"
        import json
        cfg = json.loads((Path(model_dir) / "config.json").read_text())
        self.tied = bool(cfg.get("tie_word_embeddings", (cfg.get("text_config") or {}).get("tie_word_embeddings", False)))

    def _expand_fused_siblings(self, edited: set[str], restored: set[str]) -> set[str]:
        """For any fused pair (e.g. w1/w3, wq_a/wkv) where one half is swapped, include the untouched sibling raw."""
        extra: set[str] = set()
        present = edited | restored
        for k in present:
            for a, b in _FUSED_SIBLINGS:
                sib = k.replace(a, b) if a in k else (k.replace(b, a) if b in k else "")
                if sib and sib not in present and sib in self.store.where:
                    extra.add(sib)
        return extra

    def _raw_torch(self, k: str) -> "torch.Tensor":
        import torch
        raw, shape, dt = self.store.get_raw(k)
        if dt == "F8_E4M3":
            return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(shape).view(torch.float8_e4m3fn)
        if dt == "F8_E8M0":
            return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(shape).view(torch.float8_e8m0fnu)
        if dt == "BF16":
            return torch.frombuffer(bytearray(raw), dtype=torch.uint16).reshape(shape).view(torch.bfloat16)
        tmap = {"F16": torch.float16, "F32": torch.float32}
        return torch.frombuffer(bytearray(raw), dtype=tmap[dt]).reshape(shape)

    def _write(self, edited: dict[str, np.ndarray], raw_keys: set[str]) -> str:
        import torch
        from safetensors.torch import save_file
        from wsp.sandbox.store import f32_to_block_fp8_e8m0
        out = {}
        for k in raw_keys:
            out[k] = self._raw_torch(k)
            sk = self.store.scale_key(k)
            if sk is not None:
                out[sk] = self._raw_torch(sk)
        for k, v in edited.items():
            dt = self.store.dtype(k)
            if dt == "F8_E4M3":
                sk = self.store.scale_key(k)
                if sk is None:
                    raise ValueError(f"F8_E4M3 weight {k} has no companion scale tensor")
                wshape = self.store.shape(k)
                sshape = self.store.shape(sk)
                block = (wshape[0] // sshape[0], wshape[1] // sshape[1])
                w_u8, s_u8 = f32_to_block_fp8_e8m0(v, block=block)
                out[k] = torch.from_numpy(np.ascontiguousarray(w_u8)).view(torch.float8_e4m3fn)
                out[sk] = torch.from_numpy(np.ascontiguousarray(s_u8)).view(torch.float8_e8m0fnu)
            else:
                tdt = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[dt]
                out[k] = torch.from_numpy(np.ascontiguousarray(v, np.float32)).to(tdt)
        fd, p = tempfile.mkstemp(prefix="wsp_swap_", suffix=".safetensors", dir=_shm_dir())
        os.close(fd)
        save_file(out, p)
        os.chmod(p, 0o600)
        return p

    def swap(self, entries: dict | None, tag: str = "edit") -> dict:
        entries = entries or {}
        if self.tied and any("embed_tokens" in k for k in entries):
            raise ValueError("embedding edit on a tied-embedding model: in-place swap would also change lm_head; "
                             "materialise an untied checkpoint instead")
        new = {k: self.store.get(k) + d.dense() for k, d in entries.items()}
        restore = self.touched - set(new)
        siblings = self._expand_fused_siblings(set(new), restore)
        info = {"tag": tag, "applied": len(new), "restored": len(restore)}
        if new or restore:
            p = self._write(new, restore | siblings)
            try:
                loaded = self.llm.collective_rpc("wsp_load", args=(p,))[0]
            finally:
                os.unlink(p)
            info["vllm_params"] = len(loaded)
        self.llm.reset_prefix_cache()
        self.touched = set(new)
        self.tag = tag
        return info

    def probe_residuals(self, prompt_ids: list[list[int]], layers: list[int]) -> np.ndarray:
        """Extract last-prompt-token residual activations [n_prompts, len(layers), hidden] via TP collective_rpc."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        if not prompt_ids:
            return np.zeros((0, len(layers), 0), dtype=np.float16)
        sp = SamplingParams(n=1, temperature=0.0, max_tokens=1)
        rows = []
        for p in prompt_ids:
            self.llm.reset_prefix_cache()   # ensure full eager prefill so forward hooks fire bit-exact even under FULL_DECODE_ONLY
            self.llm.collective_rpc("wsp_probe_arm", args=(list(layers),))
            try:
                self.llm.generate([TokensPrompt(prompt_token_ids=p)], sp, use_tqdm=False)
                res = self.llm.collective_rpc("wsp_probe_pop", args=([-1],))
            except Exception:
                self.llm.collective_rpc("wsp_probe_clear")
                raise
            r0 = next(x for x in res if x["rank"] == 0)
            rows.append(np.frombuffer(r0["bytes"], dtype=np.float16).reshape(tuple(r0["shape"])).copy())
        return np.concatenate(rows, axis=0)

    def probe_logprobs_last(self, prompt_ids: list[list[int]], n_last: int, vocab_size: int) -> np.ndarray:
        """Exact full-vocab log_softmax [n_prompts, n_last, vocab_size] float32 via TP ParallelLMHead."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        if not prompt_ids:
            return np.zeros((0, n_last, vocab_size), dtype=np.float32)
        sp = SamplingParams(n=1, temperature=0.0, max_tokens=1)
        offs = list(range(-int(n_last), 0))
        rows = []
        for p in prompt_ids:
            self.llm.reset_prefix_cache()
            self.llm.collective_rpc("wsp_logits_arm")
            try:
                self.llm.generate([TokensPrompt(prompt_token_ids=p)], sp, use_tqdm=False)
                res = self.llm.collective_rpc("wsp_logits_pop", args=(offs, int(vocab_size)))
            except Exception:
                self.llm.collective_rpc("wsp_logits_clear")
                raise
            r0 = next(x for x in res if x["rank"] == 0)
            arr = np.frombuffer(r0["bytes"], dtype=np.float16).reshape(tuple(r0["shape"])).astype(np.float32)
            rows.append(arr)
        return np.stack(rows, axis=0)

    def probe_writer_inputs(self, prompt_ids: list[list[int]], names: list[str], n_last: int = 1) -> dict[str, np.ndarray]:
        """Extract last ``n_last`` prompt-token writer inputs {hf_name: [n_prompts * n_last, in_dim] float32} across TP ranks."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        if not prompt_ids or not names:
            return {}
        exp_in = {k: int(self.store.shape(k)[1]) for k in names}
        sp = SamplingParams(n=1, temperature=0.0, max_tokens=1)
        offs = list(range(-int(n_last), 0))
        acc: dict[str, list[np.ndarray]] = {k: [] for k in names}
        for p in prompt_ids:
            self.llm.reset_prefix_cache()
            self.llm.collective_rpc("wsp_writers_arm", args=(list(names),))
            try:
                self.llm.generate([TokensPrompt(prompt_token_ids=p)], sp, use_tqdm=False)
                res = self.llm.collective_rpc("wsp_writers_pop", args=(offs, exp_in))
            except Exception:
                self.llm.collective_rpc("wsp_writers_clear")
                raise
            r0 = next(x for x in res if x["rank"] == 0)
            for k, (shp, raw) in r0["tensors"].items():
                acc[k].append(np.frombuffer(raw, dtype=np.float16).reshape(tuple(shp)).astype(np.float32))
        return {k: np.concatenate(vs, axis=0) for k, vs in acc.items()}

    def probe_residuals_and_writers(
        self,
        prompt_ids: list[list[int]],
        layers: list[int],
        names: list[str],
        n_last: int = 1,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Capture both residuals [n_prompts * n_last, len(layers), hidden] and writer/reader inputs in one forward pass."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        if not prompt_ids:
            return np.zeros((0, len(layers), 0), dtype=np.float32), {}
        exp_in = {k: int(self.store.shape(k)[1]) for k in names}
        sp = SamplingParams(n=1, temperature=0.0, max_tokens=1)
        offs = list(range(-int(n_last), 0))
        res_rows: list[np.ndarray] = []
        acc: dict[str, list[np.ndarray]] = {k: [] for k in names}
        for p in prompt_ids:
            self.llm.reset_prefix_cache()
            self.llm.collective_rpc("wsp_probe_arm", args=(list(layers),))
            self.llm.collective_rpc("wsp_writers_arm", args=(list(names),))
            try:
                self.llm.generate([TokensPrompt(prompt_token_ids=p)], sp, use_tqdm=False)
                r_res = self.llm.collective_rpc("wsp_probe_pop", args=(offs,))
                w_res = self.llm.collective_rpc("wsp_writers_pop", args=(offs, exp_in))
            except Exception:
                self.llm.collective_rpc("wsp_probe_clear")
                self.llm.collective_rpc("wsp_writers_clear")
                raise
            r0 = next(x for x in r_res if x["rank"] == 0)
            res_rows.append(np.frombuffer(r0["bytes"], dtype=np.float16).reshape(tuple(r0["shape"])).astype(np.float32))
            w0 = next(x for x in w_res if x["rank"] == 0)
            for k, (shp, raw) in w0["tensors"].items():
                acc[k].append(np.frombuffer(raw, dtype=np.float16).reshape(tuple(shp)).astype(np.float32))
        return np.concatenate(res_rows, axis=0), {k: np.concatenate(vs, axis=0) for k, vs in acc.items()}
