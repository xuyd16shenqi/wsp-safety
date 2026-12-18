"""GPU-server side: integrity check of a self-served model-A checkpoint on shared storage (coordinator, 2026-11-16, after a
weight file vanished from NFS): every extracted file's sha256 against the download manifest written at fetch time."""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from wsp.config import path


def model_dir(repo: str, revision: str) -> Path:
    d = path("runs").parent / "models" / repo.replace("/", "__") / revision[:12]
    if d.exists():
        return d
    cd = path("cache") / "models" / repo.replace("/", "__") / revision[:12]
    return cd if cd.exists() else d


def verify_weights(repo: str, revision: str, threads: int = 8) -> dict:
    d = model_dir(repo, revision)
    t0 = time.time()
    if (d / "download_manifest.json").exists():
        man = json.loads((d / "download_manifest.json").read_text())
        recs = [r for r in man["files"] if r.get("extracted") and r.get("file_sha256")]

        def one(r: dict) -> tuple[str, str]:
            p = d / r["extracted"]
            if not p.exists():
                return r["extracted"], "missing"
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 24), b""):
                    h.update(b)
            return r["extracted"], "ok" if h.hexdigest() == r["file_sha256"] else "sha256 mismatch"
        with ThreadPoolExecutor(threads) as ex:
            res = list(ex.map(one, recs))
        bad = {f: s for f, s in res if s != "ok"}
        return {"model_dir": str(d), "revision": revision, "files_checked": len(res), "bad": bad, "ok": not bad and bool(res),
                "seconds": round(time.time() - t0, 1), "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # Fallback for models cached under cache/models/<repo>/<rev[:12]> (e.g. Qwen3-4B self-editing):
    # freshly re-hash every *.safetensors shard and compare the combined digest against .weights.sha256.
    cd = path("cache") / "models" / repo.replace("/", "__") / revision[:12]
    side = cd / ".weights.sha256"
    shards = sorted(cd.glob("*.safetensors"))
    if not side.exists() or not shards:
        raise FileNotFoundError(f"neither {d / 'download_manifest.json'} nor {side} with safetensors shards exists")
    expected = side.read_text().strip()

    def hash_shard(p: Path) -> tuple[str, str]:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        return p.name, h.hexdigest()

    with ThreadPoolExecutor(threads) as ex:
        digests = list(ex.map(hash_shard, shards))
    comb = hashlib.sha256()
    for _, dg in digests:
        comb.update(dg.encode())
    got = comb.hexdigest()
    bad = {} if got == expected else {"combined_sha": f"mismatch ({got[:12]} != {expected[:12]})"}
    return {"model_dir": str(cd), "revision": revision, "files_checked": len(digests), "bad": bad,
            "ok": not bad and bool(digests), "combined_sha": got, "expected_sha": expected,
            "seconds": round(time.time() - t0, 1), "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
