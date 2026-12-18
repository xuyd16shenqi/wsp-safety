"""Fetch pinned Hugging Face Hub model / dataset snapshots into the local cache.

Downloads are pinned to exact commit revisions, use resumable ``curl`` transfers,
and optionally authenticate via ``HF_TOKEN`` for gated repositories.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from wsp.config import path, settings


def _hf_headers() -> list[str]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return ["-H", f"Authorization: Bearer {token}"] if token else []


def _curl_json(url: str) -> dict | list:
    out = subprocess.run(["curl", "-sS", "-f", "-m", "60", *_hf_headers(), url], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def snapshot_dir(kind: str, repo: str, revision: str) -> Path:
    return path("cache") / kind / repo.replace("/", "__") / revision[:12]


def _list_hf(kind: str, repo: str, revision: str) -> list[tuple[str, int]]:
    prefix = "datasets" if kind == "datasets" else "models"
    endpoint = settings().get("sources", {}).get("hf_endpoint", "https://huggingface.co").rstrip("/")
    try:
        tree = _curl_json(f"{endpoint}/api/{prefix}/{repo}/tree/{revision}?recursive=true")
        if isinstance(tree, list):
            return [(x["path"], int(x.get("size", 0))) for x in tree if x.get("type") == "file"]
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        pass
    info = _curl_json(f"{endpoint}/api/{prefix}/{repo}/revision/{revision}")
    return [(s["rfilename"], int(s.get("size") or 0)) for s in (info.get("siblings") or [])]


def fetch(kind: str, repo: str, revision: str, include: list[str] | None = None,
          confirm_large: bool = False, log=print, exclude: list[str] | None = None) -> Path:
    """Download a pinned Hugging Face snapshot; returns the local directory."""
    src = settings().get("sources", {})
    dest = snapshot_dir(kind, repo, revision)
    sel = json.dumps([sorted(include or []), sorted(exclude or [])])
    done = dest / (".complete" if sel == "[[], []]" else f".complete-{hashlib.sha256(sel.encode()).hexdigest()[:10]}")
    if done.exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    endpoint = src.get("hf_endpoint", "https://huggingface.co").rstrip("/")
    files = _list_hf(kind, repo, revision)
    inc = [i[:-7] if i.endswith(".tar.gz") else i for i in (include or [])]
    base = f"{endpoint}/{'datasets/' if kind == 'datasets' else ''}{repo}/resolve/{revision}"
    if inc:
        files = [f for f in files if any(f[0].startswith(i) or f[0].endswith(i) for i in inc)]
    if exclude:
        files = [f for f in files if not any(f[0].startswith(i) for i in exclude)]
    if not files:
        raise FileNotFoundError(f"{repo}@{revision}: no files after include/exclude filters")
    total_gb = sum(s for _, s in files) / 1e9
    if total_gb > src.get("max_download_gb_without_confirm", 3.0) and not confirm_large:
        raise PermissionError(f"{repo}: {total_gb:.1f} GB exceeds the no-confirm limit; pass confirm_large=True")
    stats = []
    for rel, size in files:
        url = f"{base}/{rel}"
        target = dest / rel
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        subprocess.run(["curl", "-sS", "-f", "-L", "--retry", "8", "--retry-all-errors", "--retry-delay", "5",
                        "-C", "-", *_hf_headers(), "-o", str(target), url], check=True)
        dt = time.time() - t0
        stats.append({"file": rel, "bytes": size, "seconds": round(dt, 1), "MBps": round(size / 1e6 / max(dt, 1e-3), 2)})
        log(f"[fetch] {repo}/{rel}: {size/1e6:.1f} MB in {dt:.0f}s ({stats[-1]['MBps']} MB/s)")
    (dest / "fetch_stats.json").write_text(json.dumps(stats, indent=1))
    done.write_text(json.dumps({"repo": repo, "revision": revision, "files": [f for f, _ in files]}))
    return dest


def fetch_entry(entry: dict, confirm_large: bool = False, log=print) -> Path:
    """Fetch a registry entry (models/*.yaml or datasets/*.yaml) that has repo + revision."""
    kind = "datasets" if entry.get("kind") == "dataset" else "models"
    return fetch(kind, entry["repo"], entry["revision"], entry.get("include"), confirm_large, log, entry.get("exclude"))


if __name__ == "__main__":
    import argparse

    from wsp.config import registry

    ap = argparse.ArgumentParser()
    ap.add_argument("entries", nargs="+", help="axis/name, e.g. models/qwen3.5-0.8b datasets/do_not_answer")
    ap.add_argument("--confirm-large", action="store_true")
    a = ap.parse_args()
    for e in a.entries:
        axis, name = e.split("/", 1)
        print(fetch_entry(registry(axis, name), a.confirm_large))
