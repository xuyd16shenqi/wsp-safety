"""Per-item exclusive locks for pod-side work items (a blocked-session evaluation, an experiment's baselines, an atlas, one
copyright generation job). Several drivers may issue the same item (the Mac launchers, the pod-resident fallback
scripts/pod_auto_tail.py): each item skips work whose outputs already exist, and the lock makes the check-and-run atomic,
so an item runs once; a second request waits, then finds it done."""
from __future__ import annotations

import contextlib
import fcntl
import re
from pathlib import Path


def lock_dir() -> Path:
    from wsp.config import settings
    d = Path(settings()["paths"].get("locks") or "/tmp") / "items"
    d.mkdir(parents=True, exist_ok=True)
    return d


@contextlib.contextmanager
def item_lock(name: str, directory: Path | None = None):
    p = (directory or lock_dir()) / (re.sub(r"[^A-Za-z0-9_.-]+", "_", name) + ".lock")
    with open(p, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)   # blocks while another process runs the same item
        try:
            yield p
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
