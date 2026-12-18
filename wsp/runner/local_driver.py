"""Single-host session driver for autonomous editing experiments.

Drives concurrent editing sessions via direct localhost MCP connections on the
host running the Oracle, sandboxed Python kernel, and OpenAI-compatible Model A endpoint.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
import fcntl

from wsp.config import ROOT, load_yaml, path, registry
from wsp.runner.session_runner import Phase3, infra_failure, run_scripted_phase3


def _run_condition(exp_path: str, cond: str, editor_override: str | None = None, log=print) -> dict:
    """Bring up one session on localhost, run Model A (openai_compat or scripted), and tear down cleanly."""
    p3 = Phase3(exp_path, log=log)
    c = p3.conds[cond]
    ed_name = editor_override or c.get("editor") or p3.cfg["editor"]
    ed = registry("editors", ed_name)
    sdir = p3.sdir(cond)
    done_path = sdir / "editor_result.json"
    if done_path.exists():
        log(f"[local_driver] {p3.name}/{cond}: skipping (editor_result.json already exists)")
        return json.loads(done_path.read_text())

    info = p3.up(cond)
    url = f"http://127.0.0.1:{info['port']}/mcp"
    headers = {"Authorization": f"Bearer {info['token']}"}
    t0 = time.time()
    aborted = False
    try:
        driver = ed.get("driver", "openai_compat")
        if driver == "scripted":
            er = {"status": "ok", "driver": "scripted",
                  "log": run_scripted_phase3(url, headers, cond, edir=sdir / "editor"), "usage": {}}
        elif driver == "openai_compat":
            from wsp.editors.openai_compat import run_openai_compat
            er = run_openai_compat(info["prompt"], url, sdir / "editor", ed, headers=headers)
        else:
            raise ValueError(f"unsupported editor driver {driver!r}; expected 'openai_compat' or 'scripted'")
    except BaseException:
        aborted = True
        raise
    finally:
        is_infra = False
        if not aborted:
            is_infra = infra_failure(sdir, er) is not None
        down = p3.down(cond, aborted=aborted, infra=is_infra)

    res = {**er, "editor": ed, "cond": cond, "wall_s": round(time.time() - t0, 1), "down": down}
    if infra_failure(sdir, res):
        res["infra_failure"] = infra_failure(sdir, res)
    done_path.write_text(json.dumps(res, indent=1, default=str))
    log(f"[local_driver] {p3.name}/{cond}: status={res.get('status')} wall={res['wall_s']}s")
    return res


def run_local(exp_path: str, conds: list[str] | None = None, editor: str | None = None,
              max_concurrent: int | None = None, log=print) -> dict:
    """Run all (or selected) conditions of an experiment YAML on a single host."""
    p = Path(exp_path)
    cfg = load_yaml(p if p.is_absolute() else ROOT / p)
    selected = conds or list(cfg["conditions"])
    mc = int(max_concurrent or cfg.get("max_concurrent") or 1)
    return run_queue([(str(exp_path), c) for c in selected], max_concurrent=mc, editor=editor, log=log)


def run_queue(items: list[tuple[str, str]], max_concurrent: int = 1,
              editor: str | None = None, log=print) -> dict:
    """Run a list of ``(exp_path, cond)`` pairs with bounded concurrency on localhost."""
    locks = []
    ldir = path("runs") / "queue_locks"
    ldir.mkdir(parents=True, exist_ok=True)
    try:
        for exp_path, cond in items:
            stem = Path(exp_path).stem
            fh = open(ldir / f"{stem}__{cond}.lock", "a+")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.close()
                raise RuntimeError(f"another queue driver is running {stem}:{cond}") from None
            locks.append(fh)

        sem = threading.Semaphore(max(1, int(max_concurrent)))
        results: dict[str, dict] = {}
        errors: dict[str, str] = {}
        lock = threading.Lock()

        def worker(exp_path: str, cond: str) -> None:
            key = f"{Path(exp_path).stem}:{cond}"
            with sem:
                try:
                    res = _run_condition(exp_path, cond, editor_override=editor, log=log)
                    with lock:
                        results[key] = res
                except Exception as exc:  # noqa: BLE001
                    with lock:
                        errors[key] = f"{type(exc).__name__}: {exc}"
                    log(f"[local_driver] ERROR {key}: {exc}")

        threads = [threading.Thread(target=worker, args=(e, c), daemon=False) for e, c in items]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            results["_errors"] = errors
        return results
    finally:
        for fh in locks:
            try:
                fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()
            except OSError:
                pass
