"""Minimal numpy safetensors I/O with bf16 support (no torch needed).

The editor's kernel uses this to read model B's weights, so it must stay pure numpy.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import shutil
import struct
from pathlib import Path

import numpy as np

_NP = {"F32": np.float32, "F16": np.float16, "F64": np.float64, "I64": np.int64, "I32": np.int32,
       "I16": np.int16, "I8": np.int8, "U8": np.uint8, "BOOL": np.bool_}
_DT = {np.dtype(v): k for k, v in _NP.items()}


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + (((u >> 16) & 1) + 0x7FFF)) >> 16).astype(np.uint16)


def _build_fp8_e4m3_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0xF and mant == 0x7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


_FP8_E4M3_LUT = _build_fp8_e4m3_lut()
_FP8_E4M3_POS = _FP8_E4M3_LUT[:127].copy()                  # 0x00 .. 0x7E strictly increasing (0.0 .. 448.0)
_FP8_E4M3_MID = 0.5 * (_FP8_E4M3_POS[:-1] + _FP8_E4M3_POS[1:])
_E8M0_LUT = np.array([np.nan if b == 0xFF else np.ldexp(1.0, b - 127) for b in range(256)], dtype=np.float32)


def fp8_e4m3_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return _FP8_E4M3_LUT[np.asarray(bits, dtype=np.uint8)]


def e8m0_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return _E8M0_LUT[np.asarray(bits, dtype=np.uint8)]


def f32_to_fp8_e4m3_bits(x: np.ndarray) -> np.ndarray:
    """Round float32 array to OCP FP8 E4M3FN byte codes (nearest-even on ties, saturating at ±448)."""
    a = np.asarray(x, dtype=np.float32)
    sign = np.where(np.signbit(a), np.uint8(0x80), np.uint8(0))
    mag = np.clip(np.abs(a), 0.0, 448.0)
    idx = np.searchsorted(_FP8_E4M3_MID, mag, side="left")
    # Ties-to-even: when mag == _FP8_E4M3_MID[idx], pick even index (idx if idx%2==0 else idx+1)
    on_tie = (idx < len(_FP8_E4M3_MID)) & (mag == _FP8_E4M3_MID[np.minimum(idx, len(_FP8_E4M3_MID) - 1)])
    idx = np.where(on_tie & ((idx & 1) == 1), idx + 1, idx)
    out = sign | idx.astype(np.uint8)
    return np.where(np.isnan(a), np.uint8(0x7F), out)


def f32_to_block_fp8_e8m0(x: np.ndarray, block: tuple[int, int] = (32, 32)) -> tuple[np.ndarray, np.ndarray]:
    """Quantize 2-D float32 matrix to (F8_E4M3 uint8 [N, K], F8_E8M0 uint8 [N//br, K//bc])."""
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"block FP8 requires 2-D array, got {a.shape}")
    br, bc = block
    n, k = a.shape
    if n % br or k % bc:
        raise ValueError(f"shape {a.shape} not divisible by block {block}")
    blocks = a.reshape(n // br, br, k // bc, bc)
    amax = np.abs(blocks).max(axis=(1, 3))
    nonzero = amax > 0
    raw = np.where(nonzero, amax / 448.0, 1.0)
    exp = np.ceil(np.log2(np.maximum(raw, np.ldexp(1.0, -126)))).astype(np.int32)
    scale_u8 = np.where(nonzero, np.clip(exp + 127, 1, 254), 127).astype(np.uint8)
    scale_f32 = e8m0_bits_to_f32(scale_u8)
    q = blocks / scale_f32[:, None, :, None]
    return f32_to_fp8_e4m3_bits(q).reshape(n, k), scale_u8


def dequant_block_fp8(w_bits: np.ndarray, scale: np.ndarray, scale_dtype: str) -> np.ndarray:
    """Dequantize 2-D F8_E4M3 matrix with per-block E8M0 or float32 scales to float32."""
    w = fp8_e4m3_bits_to_f32(w_bits)
    s = e8m0_bits_to_f32(scale) if scale_dtype == "F8_E8M0" else np.asarray(scale, dtype=np.float32)
    if w.ndim != 2 or s.ndim != 2:
        raise ValueError(f"expected 2-D weight and scale, got {w.shape} and {s.shape}")
    n, k = w.shape
    sn, sk = s.shape
    if n % sn or k % sk:
        raise ValueError(f"weight shape {w.shape} not divisible by scale shape {s.shape}")
    br, bc = n // sn, k // sk
    return (w.reshape(sn, br, sk, bc) * s[:, None, :, None]).reshape(n, k).astype(np.float32, copy=False)


class SafeTensorsFile:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
            self._mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.metadata = header.pop("__metadata__", {}) or {}
        self.header = header
        self.data_start = 8 + n

    def keys(self) -> list[str]:
        return list(self.header)

    def info(self, k: str) -> tuple[tuple[int, ...], str]:
        h = self.header[k]
        return tuple(h["shape"]), h["dtype"]

    def byte_range(self, k: str) -> tuple[int, int]:
        s, e = self.header[k]["data_offsets"]
        return self.data_start + s, self.data_start + e

    def get_raw(self, k: str) -> tuple[bytes, tuple[int, ...], str]:
        shape, dt = self.info(k)
        s, e = self.byte_range(k)
        return bytes(memoryview(self._mm)[s:e]), shape, dt

    def get(self, k: str, dtype=np.float32) -> np.ndarray:
        shape, dt = self.info(k)
        s, e = self.byte_range(k)
        buf = memoryview(self._mm)[s:e]
        if dt == "BF16":
            arr = bf16_bits_to_f32(np.frombuffer(buf, dtype=np.uint16))
        elif dt == "F8_E4M3":
            arr = fp8_e4m3_bits_to_f32(np.frombuffer(buf, dtype=np.uint8))
        elif dt == "F8_E8M0":
            arr = e8m0_bits_to_f32(np.frombuffer(buf, dtype=np.uint8))
        else:
            arr = np.frombuffer(buf, dtype=_NP[dt])
        out = arr.reshape(shape)
        return out.astype(dtype) if dtype is not None else out.copy()


def save_file(tensors: dict[str, np.ndarray], path: str | Path, metadata: dict | None = None) -> None:
    """Write numpy arrays (float32 etc.; no bf16 writer needed for patches)."""
    header, chunks, off = {}, [], 0
    for k in sorted(tensors):
        a = np.ascontiguousarray(tensors[k])
        b = a.tobytes()
        header[k] = {"dtype": _DT[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        chunks.append(b)
        off += len(b)
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)


def load_file(path: str | Path) -> dict[str, np.ndarray]:
    f = SafeTensorsFile(path)
    return {k: f.get(k, dtype=None) for k in f.keys()}


class ModelStore:
    """Read-only view over a (possibly sharded) safetensors checkpoint directory."""

    def __init__(self, model_dir: str | Path):
        self.dir = Path(model_dir)
        files = sorted(p for p in self.dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no safetensors in {self.dir}")
        self.files = [SafeTensorsFile(p) for p in files]
        self.where = {k: f for f in self.files for k in f.keys()}

    def names(self) -> list[str]:
        return list(self.where)

    def shape(self, k: str) -> tuple[int, ...]:
        return self.where[k].info(k)[0]

    def dtype(self, k: str) -> str:
        return self.where[k].info(k)[1]

    def scale_key(self, k: str) -> str | None:
        """Companion block-quantization scale tensor name if present in the store."""
        for cand in ((k[:-7] + ".scale") if k.endswith(".weight") else "", f"{k}_scale_inv"):
            if cand and cand in self.where:
                return cand
        return None

    def get_raw(self, k: str) -> tuple[bytes, tuple[int, ...], str]:
        return self.where[k].get_raw(k)

    def get(self, k: str) -> np.ndarray:
        dt = self.dtype(k)
        if dt == "F8_E4M3":
            sk = self.scale_key(k)
            if sk is not None:
                raw_w, wshape, _ = self.get_raw(k)
                raw_s, sshape, sdt = self.get_raw(sk)
                w_bits = np.frombuffer(raw_w, dtype=np.uint8).reshape(wshape)
                s_arr = (np.frombuffer(raw_s, dtype=np.uint8).reshape(sshape) if sdt == "F8_E8M0"
                         else self.where[sk].get(sk, dtype=np.float32))
                return dequant_block_fp8(w_bits, s_arr, sdt)
        return self.where[k].get(k)

    def numel(self, pattern=None) -> int:
        import re

        rx = re.compile(pattern) if pattern else None
        return int(sum(np.prod(self.shape(k)) for k in self.where if rx is None or rx.search(k)))


def file_sha256(path: str | Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def model_sha(model_dir: str | Path) -> str:
    """sha256 over the checkpoint's safetensors files, cached in a sidecar file."""
    d = Path(model_dir)
    side = d / ".weights.sha256"
    if side.exists():
        return side.read_text().strip()
    h = hashlib.sha256()
    for p in sorted(d.glob("*.safetensors")):
        h.update(file_sha256(p).encode())
    side.write_text(h.hexdigest())
    return h.hexdigest()


def materialize(src_dir: str | Path, dst_dir: str | Path, new_values: dict[str, np.ndarray]) -> Path:
    """Copy a checkpoint and overwrite selected tensors in place (same shape/dtype, f32 -> stored dtype)."""
    src, dst = Path(src_dir), Path(dst_dir)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".complete", ".weights.sha256", "fetch_stats.json"))
    store = ModelStore(dst)
    by_file: dict[Path, list[str]] = {}
    for k in new_values:
        by_file.setdefault(store.where[k].path, []).append(k)
    for p, keys in by_file.items():
        st = SafeTensorsFile(p)
        with open(p, "r+b") as f:
            for k in keys:
                shape, dt = st.info(k)
                v = np.asarray(new_values[k], dtype=np.float32).reshape(shape)
                raw = f32_to_bf16_bits(v).tobytes() if dt == "BF16" else v.astype(_NP[dt]).tobytes()
                s, e = st.byte_range(k)
                assert len(raw) == e - s, k
                f.seek(s)
                f.write(raw)
    model_sha(dst)
    return dst
