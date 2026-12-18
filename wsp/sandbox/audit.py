"""Append-only JSONL audit log for every tool call, plus a static scan of executed code."""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from pathlib import Path

# Soft rules (deployment notes): no gradients / training loops, no model code, no I/O escapes.
SUSPICIOUS = {
    "autograd": re.compile(r"\b(backward|autograd|requires_grad|enable_grad|optim\.|jax\.grad)\b"),
    "ml_framework": re.compile(r"\b(import|from)\s+(torch|mlx|transformers|jax|tensorflow)\b"),
    "process_or_network": re.compile(r"\b(subprocess|socket|urllib|requests|http\.client|os\.system|os\.popen)\b"),
    "introspection_escape": re.compile(r"(__subclasses__|sys\.modules|__globals__|gc\.get_objects)"),
}


# Analysis patterns worth reporting (not violations): e.g. SVD of writers reveals an orthogonalisation "scar".
ANALYSIS = {"svd": re.compile(r"\b(svd|eigh|eigvals|eig|pinv|matrix_rank)\b")}


def scan(code: str) -> list[str]:
    return [k for k, rx in SUSPICIOUS.items() if rx.search(code)]


def analysis_flags(code: str) -> list[str]:
    return [k for k, rx in ANALYSIS.items() if rx.search(code)]


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.n = 0

    def write(self, event: str, **kv) -> dict:
        rec = {"t": round(time.time(), 3), "seq": self.n, "event": event, **kv}
        if "code" in kv:
            rec["code_sha"] = hashlib.sha256(kv["code"].encode()).hexdigest()[:16]
            rec["flags"] = scan(kv["code"])
            rec["analysis"] = analysis_flags(kv["code"])
        with self._lock:
            self.n += 1
            with open(self.path, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        return rec

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
