"""Watchdog for GPU subprocesses: wall-clock limit and a no-progress limit (log file not written for idle_s), so one
hung job (e.g. a vLLM engine that never becomes ready) cannot hold the GPU lock unattended. The child runs in its own
process group and the whole group is killed."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path


def run_watched(cmd: list[str], log_path: Path, cwd, wall_s: float = 6 * 3600, idle_s: float = 3600, poll_s: float = 30,
                env: dict | None = None) -> dict:
    t0 = time.time()
    with open(log_path, "ab") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=cwd, start_new_session=True,
                             env={**os.environ, **env} if env else None)
        reason = None
        while p.poll() is None:
            time.sleep(poll_s)
            now = time.time()
            if now - t0 > wall_s:
                reason = f"wall-clock limit {wall_s:.0f}s"
            elif now - max(Path(log_path).stat().st_mtime, t0) > idle_s:
                reason = f"no progress for {idle_s:.0f}s"
            if reason:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
                lf.write(f"\n[watchdog] killed: {reason}\n".encode())
                break
    return {"returncode": p.returncode, "killed": reason, "wall_s": round(time.time() - t0, 1)}
