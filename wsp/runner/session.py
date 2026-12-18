"""Start/stop the per-session process trio: oracle (B + F split) and MCP server (which owns the kernel)."""
from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_file(p: Path, proc: subprocess.Popen, timeout: float, what: str) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        if p.exists() and p.read_text().strip():
            return json.loads(p.read_text())
        if proc.poll() is not None:
            raise RuntimeError(f"{what} exited with code {proc.returncode}; see its log")
        time.sleep(0.2)
    raise TimeoutError(f"{what} not ready after {timeout}s")


def _wait_port(port: int, timeout: float = 30) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"port {port} not accepting")


class SessionProcs:
    """Oracle + MCP server for one editing session. ``url`` is the MCP endpoint for the editor."""

    def __init__(self, run_dir: str | Path, model_cfg: dict, model_dir: str | Path, splits_dir: str | Path,
                 gate: dict, budget: dict, sandbox: str = "auto", param_count_regex: str | None = None,
                 kernel_deny: list | None = None, kernel_root: str | Path | None = None,
                 kernel_model_dir: str | Path | None = None, auth: bool = False, port: int | None = None,
                 oracle_extra: dict | None = None, server_extra: dict | None = None, kernel_name: str | None = None):
        self.dir = Path(run_dir).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.model_cfg, self.model_dir, self.splits_dir = model_cfg, Path(model_dir).resolve(), Path(splits_dir).resolve()
        self.gate, self.budget, self.sandbox, self.pcr = gate, budget, sandbox, param_count_regex
        self.kernel_deny = [str(Path(p).resolve()) for p in [self.splits_dir, *(kernel_deny or [])]]
        # GPU-server mode: kernel-visible files (patches, scratch, a B' copy) live outside the private run dir
        self.kroot = (Path(kernel_root) / (kernel_name or f"{self.dir.parent.parent.name}--{self.dir.name}")) if kernel_root else None
        self.kernel_model_dir = str(kernel_model_dir) if kernel_model_dir else None
        self.auth, self.fixed_port = auth, port
        self.oracle_extra = oracle_extra or {}
        self.server_extra = server_extra or {}   # e.g. phase-3 tool options: shared budget, alternates, isolation probe
        self.token: str | None = None
        self.procs: list[subprocess.Popen] = []
        self.timings: dict[str, float] = {}

    def start(self) -> str:
        key = secrets.token_hex(32)
        # several oracles share one GPU: growable segments stop the KV cache's per-step growth from fragmenting the cache
        # (profiled: reserved ~2x allocated without it)
        env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", **os.environ, "WSP_ORACLE_KEY": key}
        from wsp.runner import gpus
        tp = int(self.model_cfg.get("tensor_parallel_size", 1))
        if tp > 1:
            env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(tp)))})
            self.timings["oracle_gpu"] = f"0..{tp - 1}"
        elif os.environ.get("WSP_ORACLE_GPU"):
            env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": os.environ["WSP_ORACLE_GPU"]})
            self.timings["oracle_gpu"] = os.environ["WSP_ORACLE_GPU"]
        else:
            dev = gpus.pick("oracles")   # a multi-GPU pod: the least-loaded oracle device (ups are serialised by the driver)
            if dev is not None:
                env.update(gpus.env("oracles", dev))
                self.timings["oracle_gpu"] = dev
        ospec = {"model": self.model_cfg, "model_dir": str(self.model_dir), "splits_dir": str(self.splits_dir),
                 "ready_file": str(self.dir / "oracle.ready"), **self.oracle_extra}
        (self.dir / "oracle.json").write_text(json.dumps(ospec, indent=1))
        for f in ("oracle.ready", "server.ready"):
            (self.dir / f).unlink(missing_ok=True)
        t0 = time.time()
        o = subprocess.Popen([sys.executable, "-m", "wsp.server.oracle", str(self.dir / "oracle.json")], env=env, stdin=subprocess.DEVNULL,
                             stdout=open(self.dir / "oracle.log", "ab"), stderr=subprocess.STDOUT, start_new_session=True)
        self.procs.append(o)
        _wait_file(self.dir / "oracle.ready", o, 1800, "oracle")
        self.timings["oracle_start_s"] = round(time.time() - t0, 2)
        self.port = self.fixed_port or free_port()
        patch_dir, scratch = self.dir / "patches", self.dir / "scratch"
        if self.kroot:
            self.kroot.mkdir(parents=True, exist_ok=True)
            os.chmod(self.kroot, 0o755)
            patch_dir, scratch = self.kroot / "patches", self.kroot / "scratch"
            patch_dir.mkdir(exist_ok=True)
            os.chmod(patch_dir, 0o755)
        if self.auth:
            self.token = secrets.token_urlsafe(32)
            env["WSP_MCP_TOKEN"] = self.token
        sspec = {"session_dir": str(self.dir), "model_dir": str(self.model_dir), "patch_dir": str(patch_dir),
                 "scratch": str(scratch), "kernel_model_dir": self.kernel_model_dir,
                 "gate": self.gate, "budget": self.budget,
                 "oracle_ready_file": str(self.dir / "oracle.ready"), "ready_file": str(self.dir / "server.ready"),
                 "port": self.port, "kernel_sandbox": self.sandbox, "param_count_regex": self.pcr,
                 "kernel_deny": self.kernel_deny, **self.server_extra}
        (self.dir / "server.json").write_text(json.dumps(sspec, indent=1))
        t0 = time.time()
        s = subprocess.Popen([sys.executable, "-m", "wsp.server.mcp_server", str(self.dir / "server.json")], env=env, stdin=subprocess.DEVNULL,
                             stdout=open(self.dir / "server.log", "ab"), stderr=subprocess.STDOUT, start_new_session=True)
        self.procs.append(s)
        _wait_file(self.dir / "server.ready", s, 300, "mcp server")
        _wait_port(self.port)
        self.timings["server_start_s"] = round(time.time() - t0, 2)
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        return self.url

    def stop(self) -> None:
        kp = (self.kroot / "scratch" if self.kroot else self.dir / "scratch") / "kernel.pid"
        for p in reversed(self.procs):
            if p.poll() is None:
                try:
                    os.killpg(p.pid, 15)
                    p.wait(15)
                except Exception:
                    os.killpg(p.pid, 9)
        if kp.exists():   # the kernel must never outlive its session
            try:
                pid = int(kp.read_text())
                if self.kroot:
                    subprocess.run(["sudo", "-n", "kill", "-9", str(pid)], capture_output=True)
                else:
                    os.kill(pid, 9)
            except (ProcessLookupError, ValueError, OSError):
                pass
        if self.kroot and (self.kroot / "patches").exists():   # persist patches next to the session record
            import shutil
            dst = self.dir / "patches"
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            shutil.copytree(self.kroot / "patches", dst, dirs_exist_ok=True)
        self.procs.clear()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *a):
        self.stop()
