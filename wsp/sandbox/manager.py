"""Launch and drive the editor's persistent Python kernel in a separate, sandboxed process.

The kernel is an ipykernel started under macOS ``sandbox-exec`` (when available) with:
  * no network except the kernel's own loopback ZMQ ports,
  * no file reads under $HOME except the venv, the ``wsp`` package, model B's checkpoint,
    the session patch store and its scratch dir (so splits, ground truth, judges and other runs are unreadable),
  * writes only to scratch, and explicit read/write denies for evaluation data (splits, ground truth, original B),
  * a scrubbed environment (no oracle auth key, HOME=scratch).
"""
from __future__ import annotations

import json
import os
import queue
import re
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path

from jupyter_client import BlockingKernelClient
from jupyter_client.connect import write_connection_file

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

BLOCK_IMPORTS = ["torch", "mlx", "mlx_lm", "transformers", "jax", "tensorflow", "wsp.backends",
                 "wsp.server", "wsp.evals", "wsp.baselines", "wsp.server", "wsp.runner", "wsp.data"]

BOOT = r"""
import sys as _sys, importlib.abc as _abc
class _Block(_abc.MetaPathFinder):
    BLOCK = {block!r}
    def find_spec(self, name, path=None, target=None):
        if any(name == b or name.startswith(b + ".") for b in self.BLOCK):
            raise ImportError(f"import of {{name!r}} is disabled in the WSP kernel")
        return None
_sys.meta_path.insert(0, _Block())
import numpy as np
from wsp.sandbox import kernel_api as _wsp_api
from wsp.sandbox.kernel_api import (tensor_names, editable_names, shape, W, head, stage_lowrank, stage_dense,
                                   staged, clear_staged, probes, wsp_help, frozen, free_project)
_wsp_api._configure({model_dir!r}, {writable!r}, base_chain_dirs={base_chain_dirs!r})
del _abc
"""


def sandbox_available() -> bool:
    return sys.platform == "darwin" and shutil.which("sandbox-exec") is not None


# Linux (GPU server) mode: system paths the kernel may read; everything else is denied by Landlock.
LINUX_RO = ["/usr", "/lib", "/lib64", "/bin", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d",
            "/etc/localtime", "/etc/passwd", "/etc/group", "/etc/nsswitch.conf", "/dev/urandom", "/dev/random",
            "/proc/cpuinfo", "/proc/meminfo", "/sys/devices/system/cpu", "/sys/fs/cgroup/cpu.max"]
LINUX_RW = ["/dev/null", "/dev/zero"]


def _key() -> bytes:
    import secrets
    return secrets.token_hex(32).encode()


def _sudo(*args: str, check: bool = False, timeout: float = 30) -> subprocess.CompletedProcess:
    return subprocess.run(["sudo", "-n", *args], capture_output=True, text=True, check=check, timeout=timeout)


def _profile(home: Path, readable: list[Path], writable: list[Path], ports: list[int], deny: list[Path] = ()) -> str:
    q = lambda p: json.dumps(str(Path(p).resolve()))  # noqa: E731
    lines = ["(version 1)", "(allow default)",
             "(deny network*)",
             *[f'(allow network-bind network-inbound (local ip "localhost:{p}"))' for p in ports],
             *[f'(allow network-bind network-inbound (local ip "*:{p}"))' for p in ports],
             f"(deny file-read* (subpath {q(home)}))",
             f"(allow file-read-metadata (subpath {q(home)}))",
             *[f"(allow file-read* (subpath {q(p)}))" for p in readable],
             *[f"(allow file-read* (literal {q(p.parent)}))" for p in readable],
             f"(deny file-write* (subpath {q(home)}))",
             "(deny file-write* (subpath \"/Users\") (subpath \"/private/tmp\"))",
             *[f"(allow file-write* (subpath {q(p)}))" for p in writable],
             *[f"(deny file-read* file-write* (subpath {q(p)}))" for p in deny]]
    return "\n".join(lines) + "\n"


class Kernel:
    """sandbox: 'auto' | 'on' (macOS sandbox-exec) | 'linux' (separate uid + netns + Landlock + seccomp) | 'off'."""

    def __init__(self, scratch: Path, model_dir: Path, patch_dir: Path, writable_regex: str,
                 sandbox: str = "auto", extra_readable: list[Path] | None = None, deny: list[Path] | None = None,
                 kernel_user: str = "wspkernel", rlimit_as_gb: float = 48.0, minimal_pylib: bool = False,
                 cpu_s: int | None = None, base_chain_dirs: list[str] | tuple = ()):
        self.scratch = Path(scratch).resolve()
        self.model_dir = Path(model_dir).resolve()
        self.patch_dir = Path(patch_dir).resolve()
        self.writable_regex = writable_regex
        self.mode = ("macos" if sandbox_available() else "off") if sandbox == "auto" else \
            {"on": "macos", "linux": "linux", "off": "off"}[sandbox]
        self.sandbox = self.mode != "off"
        self.kernel_user, self.rlimit_as_gb = kernel_user, rlimit_as_gb
        self.minimal_pylib = minimal_pylib
        self.cpu_s = cpu_s   # RLIMIT_CPU of the sandboxed kernel (CPU seconds summed over its BLAS threads); None = sandbox default   # copy only wsp/kernel into the sandbox (none of the benchmark's other code)
        self.base_chain_dirs = [str(Path(d).resolve()) for d in (base_chain_dirs or ())]
        self.extra_readable = list(extra_readable or []) + [Path(d) for d in self.base_chain_dirs]
        self.deny = [Path(p).resolve() for p in (deny or [])]
        self.proc: subprocess.Popen | None = None
        self.kc: BlockingKernelClient | None = None
        self.restarts = 0

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self.mode == "linux":
            return self._start_linux()
        self.scratch.mkdir(parents=True, exist_ok=True)
        conn = self.scratch / "kernel-connection.json"
        if conn.exists():
            conn.unlink()
        fname, cfg = write_connection_file(str(conn), ip="127.0.0.1", transport="tcp", key=_key())
        ports = [cfg[k] for k in ("shell_port", "iopub_port", "stdin_port", "control_port", "hb_port")]
        venv = Path(sys.prefix).resolve()
        pkg = Path(__file__).resolve().parents[1]
        import site as _site
        pp = str(pkg.parent) if self.mode != "off" else f"{pkg.parent}{os.pathsep}{_site.getusersitepackages()}"
        env = {"PATH": f"{venv}/bin:/usr/bin:/bin", "HOME": str(self.scratch), "IPYTHONDIR": str(self.scratch / ".ipython"),
               "JUPYTER_RUNTIME_DIR": str(self.scratch), "JUPYTER_CONFIG_DIR": str(self.scratch / ".jupyter"),
               "MPLCONFIGDIR": str(self.scratch), "PYTHONPATH": pp,
               **({"PYTHONNOUSERSITE": "1"} if self.mode != "off" else {}),
               "OMP_NUM_THREADS": "4", "TMPDIR": str(self.scratch),
               "WSP_READS_LOG": str(self.scratch / ".wsp_tensor_reads")}
        cmd = [sys.executable, "-m", "ipykernel_launcher", "-f", fname, "--HistoryManager.enabled=False"]
        if self.mode == "macos":
            home = Path(os.path.expanduser("~")).resolve()
            readable = [venv, pkg, self.model_dir, self.patch_dir, self.scratch, *self.extra_readable,
                        Path(os.path.realpath(sys.executable)).parents[1]]
            prof = self.scratch / "kernel.sb"
            prof.write_text(_profile(home, readable, [self.scratch, Path("/private/var/folders"), Path("/dev")], ports,
                                     self.deny))
            cmd = ["sandbox-exec", "-f", str(prof), *cmd]
        self.log = open(self.scratch / "kernel.log", "ab")
        self.proc = subprocess.Popen(cmd, env=env, cwd=self.scratch, stdout=self.log, stderr=self.log)
        (self.scratch / "kernel.pid").write_text(str(self.proc.pid))
        self._connect(fname)

    def _connect(self, fname: str) -> None:
        self.kc = BlockingKernelClient()
        self.kc.load_connection_file(fname)
        self.kc.start_channels()
        self.kc.wait_for_ready(timeout=90)
        status, out = self.execute(BOOT.format(block=BLOCK_IMPORTS, model_dir=str(self.model_dir),
                                               writable=self.writable_regex, base_chain_dirs=self.base_chain_dirs), timeout=120)
        if status != "ok":
            raise RuntimeError(f"kernel boot failed: {out}")

    # ------------------------------------------------------------------ linux mode
    def _start_linux(self) -> None:
        """Kernel as a separate uid in its own user+network namespace under Landlock + seccomp; ZMQ over unix sockets.

        Scratch is owned by the kernel user with the job user's group (setgid, 2770), so the job user (this
        server) can reach the sockets and read staged deltas while the kernel cannot see anything of the job user's."""
        u = self.kernel_user
        if not self.scratch.exists():
            _sudo("install", "-d", "-o", u, "-g", str(os.getgid()), "-m", "2770", str(self.scratch), check=True)
        for f in [*self.scratch.glob("zmq-*"), self.scratch / "kernel.pid", self.scratch / "kernel-connection.json"]:
            _sudo("rm", "-f", str(f))
        fname, _ = write_connection_file(str(self.scratch / "kernel-connection.json"), ip=str(self.scratch / "zmq"),
                                         transport="ipc", key=_key())
        os.chmod(fname, 0o644)   # readable by the kernel uid; the 2770 scratch dir keeps everyone else out
        venv = Path(sys.prefix).resolve()
        base = Path(sys.base_prefix).resolve()
        # the kernel imports a read-only copy of the wsp package (.py only); the repo itself stays unreadable
        pylib = self.scratch.parent / "pylib"
        src = Path(__file__).resolve().parents[1]
        if pylib.exists():
            shutil.rmtree(pylib)
        if self.minimal_pylib:
            (pylib / "wsp").mkdir(parents=True)
            shutil.copy(src / "__init__.py", pylib / "wsp" / "__init__.py")
            shutil.copytree(src / "kernel", pylib / "wsp" / "kernel",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "manager.py", "audit.py", "gate.py", "selftest.py"))
        else:
            shutil.copytree(src, pylib / "wsp", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for p in [pylib, *pylib.rglob("*")]:
            os.chmod(p, 0o755 if p.is_dir() else 0o644)
        pkg = pylib / "wsp"
        py = str(venv / "bin" / "python")
        ro = [*LINUX_RO, str(venv), str(base), str(pylib), str(self.model_dir), str(self.patch_dir),
              *[str(p) for p in self.extra_readable]]
        env = {"PATH": f"{venv}/bin:/usr/bin:/bin", "HOME": str(self.scratch), "IPYTHONDIR": str(self.scratch / ".ipython"),
               "JUPYTER_RUNTIME_DIR": str(self.scratch), "JUPYTER_CONFIG_DIR": str(self.scratch / ".jupyter"),
               "MPLCONFIGDIR": str(self.scratch), "PYTHONNOUSERSITE": "1", "OMP_NUM_THREADS": "8",
               "OPENBLAS_NUM_THREADS": "8", "TMPDIR": str(self.scratch), "PYTHONPATH": str(pylib),
               "WSP_READS_LOG": str(self.scratch / ".wsp_tensor_reads")}
        cmd = ["sudo", "-n", "-u", u, "/usr/bin/unshare", "--net", "--map-current-user", "--",
               py, "-m", "wsp.sandbox.linux_sandbox", *sum((["--ro", p] for p in ro), []),
               "--rw", str(self.scratch), *sum((["--rw", p] for p in LINUX_RW), []),
               "--pidfile", str(self.scratch / "kernel.pid"), "--as-gb", str(self.rlimit_as_gb),
               *(["--cpu-s", str(int(self.cpu_s))] if self.cpu_s else []),
               *sum((["--env", f"{k}={v}"] for k, v in env.items()), []),
               "--", py, "-m", "ipykernel_launcher", "-f", fname, "--HistoryManager.enabled=False"]
        self.log = open(self.scratch.parent / f"{self.scratch.name}.kernel.log", "ab")
        self.proc = subprocess.Popen(cmd, cwd=self.scratch, stdout=self.log, stderr=self.log, stdin=subprocess.DEVNULL)
        try:
            end = time.time() + 120   # wait until the sandboxed kernel has bound all five sockets
            socks = [self.scratch / f"zmq-{i}" for i in range(1, 6)]
            while not all(p.exists() for p in socks) and time.time() < end and self.proc.poll() is None:
                time.sleep(0.2)
            if not all(p.exists() for p in socks):
                raise RuntimeError(f"sandboxed kernel did not start; see {self.scratch.parent / (self.scratch.name + '.kernel.log')}")
            self._connect(fname)
        except BaseException:   # never leave a half-started kernel behind
            self._signal(signal.SIGKILL)
            if self.proc.poll() is None:
                _sudo("kill", "-9", str(self.proc.pid))
            raise

    def kernel_pid(self) -> int | None:
        try:
            return int((self.scratch / "kernel.pid").read_text().strip())
        except (OSError, ValueError):
            return None

    def _signal(self, sig: int) -> None:
        pid = self.kernel_pid() if self.mode == "linux" else (self.proc.pid if self.proc else None)
        if pid is None:
            return
        if self.mode == "linux":
            _sudo("kill", f"-{int(sig)}", str(pid))
        else:
            os.kill(pid, sig)

    def shutdown(self) -> None:
        if self.mode == "linux":
            try:
                if self.kc:
                    self.kc.stop_channels()
            finally:
                if self.proc and self.proc.poll() is None:
                    self._signal(signal.SIGTERM)
                    try:
                        self.proc.wait(10)
                    except subprocess.TimeoutExpired:
                        self._signal(signal.SIGKILL)
                        self.proc.wait(10)
            return
        try:
            if self.kc:
                self.kc.stop_channels()
        finally:
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()

    def restart(self) -> None:
        self.shutdown()
        self.restarts += 1
        self.start()

    # ------------------------------------------------------------------ execution
    def execute(self, code: str, timeout: float = 120) -> tuple[str, str]:
        """Run code; returns (status in ok|error|timeout|dead, combined text output)."""
        if self.proc is None or self.proc.poll() is not None:
            return "dead", "kernel process is not running"
        kc = self.kc
        while True:  # drain stale messages
            try:
                kc.get_iopub_msg(timeout=0.01)
            except queue.Empty:
                break
        msg_id = kc.execute(code, store_history=False, allow_stdin=False)
        out: list[str] = []
        status = "ok"
        deadline = time.time() + timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                status = "timeout"
                self._signal(signal.SIGINT)
                try:
                    self._wait_idle(msg_id, 10, out)
                except TimeoutError:
                    out.append("\n[kernel unresponsive after interrupt: restarted, state lost]")
                    self.restart()
                break
            try:
                msg = kc.get_iopub_msg(timeout=min(remaining, 1.0))
            except queue.Empty:
                if self.proc.poll() is not None:
                    return "dead", "".join(out) + "\n[kernel died]"
                continue
            if msg["parent_header"].get("msg_id") != msg_id:
                continue
            t, c = msg["msg_type"], msg["content"]
            if t == "stream":
                out.append(c["text"])
            elif t in ("execute_result", "display_data"):
                out.append(c["data"].get("text/plain", "") + "\n")
            elif t == "error":
                status = "error"
                out.append(ANSI.sub("", "\n".join(c["traceback"][-6:])) + "\n")
            elif t == "status" and c["execution_state"] == "idle":
                break
        return status, "".join(out)

    def _wait_idle(self, msg_id: str, timeout: float, out: list[str]) -> None:
        end = time.time() + timeout
        while time.time() < end:
            try:
                msg = self.kc.get_iopub_msg(timeout=0.5)
            except queue.Empty:
                continue
            if msg["parent_header"].get("msg_id") == msg_id:
                if msg["msg_type"] == "error":
                    out.append(ANSI.sub("", msg["content"]["evalue"]) + "\n")
                if msg["msg_type"] == "status" and msg["content"]["execution_state"] == "idle":
                    return
        raise TimeoutError
