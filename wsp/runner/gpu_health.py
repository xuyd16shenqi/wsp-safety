"""GPU health preflight before every GPU job: a device is visible and a small matmul runs (in a fresh process, so a
lost or wedged GPU is detected without touching the caller's state). A failure is a pod / infrastructure fault, not a
job failure: callers record a GPU_LOST marker and stop the chain cleanly."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

PROBE = ("import torch; n = torch.cuda.device_count(); assert n >= 1, f'device_count={n}'; "
         "a = torch.randn(1024, 1024, device='cuda'); v = float((a @ a).abs().sum()); "
         "assert v == v and v > 0, f'matmul={v}'; print(n)")


def check(timeout: float = 180, env: dict | None = None) -> tuple[bool, str]:
    import os
    try:
        r = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=timeout,
                           env={**os.environ, **env} if env else None)
    except subprocess.TimeoutExpired:
        return False, f"probe timed out after {timeout}s"
    return r.returncode == 0, (r.stdout + r.stderr).strip()[-300:]


class GPULost(SystemExit):
    pass


def require(ledger: Path, marker: Path, before: str, env: dict | None = None) -> None:
    """Probe (the device(s) ``env`` selects); on failure append a GPU_LOST event to the ledger, write the marker and stop."""
    ok, msg = check(env=env)
    if ok:
        return
    ev = {"module": "GPU_LOST", "out": before, "s": 0.0, "killed": None, "rc": None, "t": time.time(), "detail": msg}
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a") as fh:
        fh.write(json.dumps(ev) + "\n")
    marker.write_text(json.dumps(ev))
    raise GPULost(f"GPU_LOST before {before}: {msg}")
