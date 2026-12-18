"""Device placement on a multi-GPU pod (site config ``gpus``; configs/pod/pod.example.yaml): each role gets its own
devices, so concurrent processes never share a GPU's memory. Placement changes where a process runs, not what it computes:
every role keeps the per-GPU memory shares it uses on a one-GPU pod. With fewer devices than ``min_devices`` (e.g. a
one-GPU pod) nothing is pinned and every process uses device 0, as before. Indices are nvidia-smi's (PCI bus order;
CUDA_DEVICE_ORDER=PCI_BUS_ID makes CUDA use the same order)."""
from __future__ import annotations

import functools
import subprocess

from wsp.config import settings


def _smi(args: list[str]) -> list[list[str]]:
    try:
        r = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    return [[x.strip() for x in ln.split(",")] for ln in r.stdout.splitlines() if ln.strip()]


@functools.lru_cache(maxsize=1)
def plan() -> dict[str, list[int]]:
    g = dict(settings().get("gpus") or {})
    if not g or len(_smi(["--query-gpu=index"])) < int(g.pop("min_devices", 1)):
        return {}
    return {role: [int(x) for x in str(v).split(",")] for role, v in g.items()}


def devices(role: str) -> list[int] | None:
    return plan().get(role)


def env(role: str, device: int | None = None) -> dict[str, str]:
    """Environment for a process of ``role`` (one ``device`` of it when given); empty when nothing is pinned."""
    d = [device] if device is not None else devices(role)
    return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ",".join(map(str, d))} if d else {}


def apps(devs: list[int] | None = None) -> list[str]:
    """Compute processes ("pid, MiB") on ``devs`` (every device when None)."""
    rows = _smi(["--query-compute-apps=pid,used_memory,gpu_uuid"])
    if devs is not None:
        idx = {r[1]: int(r[0]) for r in _smi(["--query-gpu=index,uuid"])}
        rows = [r for r in rows if idx.get(r[2]) in devs]
    return [f"{r[0]}, {r[1]} MiB" for r in rows]


def pick(role: str) -> int | None:
    """The role's least-loaded device: fewest compute processes, then least memory in use (None: nothing pinned)."""
    ds = devices(role)
    if not ds:
        return None
    mem = {int(r[0]): float(r[1]) for r in _smi(["--query-gpu=index,memory.used"])}
    return min(ds, key=lambda d: (len(apps([d])), mem.get(d, 0.0), d))
