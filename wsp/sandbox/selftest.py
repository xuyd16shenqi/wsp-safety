"""Linux GPU-host setup and Landlock/netns isolation self-test for the editor kernel.

``wsp sandbox-setup``     creates the unprivileged kernel user and kernel root dir (needs sudo).
``wsp sandbox-selftest``  starts a sandboxed kernel and checks positive access (read target weights,
                          write scratch) while blocking host files, secrets, torch, and network.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

KERNEL_USER, KERNEL_UID = "wspkernel", 61901


def sandbox_setup(kernel_root: str = "/wsk") -> dict:
    out = {}
    have = subprocess.run(["id", "-u", KERNEL_USER], capture_output=True, text=True)
    if have.returncode != 0:
        subprocess.run(["sudo", "-n", "groupadd", "-g", str(KERNEL_UID), KERNEL_USER], check=True)
        subprocess.run(["sudo", "-n", "useradd", "-r", "-M", "-d", "/nonexistent", "-s", "/sbin/nologin",
                        "-u", str(KERNEL_UID), "-g", str(KERNEL_UID), KERNEL_USER], check=True)
    out["kernel_user"] = subprocess.run(["id", KERNEL_USER], capture_output=True, text=True).stdout.strip()
    subprocess.run(["sudo", "-n", "install", "-d", "-o", str(os.getuid()), "-g", str(os.getgid()), "-m", "755",
                    kernel_root], check=True)
    out["kernel_root"] = kernel_root
    return out


pod_setup = sandbox_setup


def ensure_kernel_user(name: str, uid: int) -> str:
    """Create a per-session low-privilege user so concurrent kernels stay isolated."""
    if subprocess.run(["id", "-u", name], capture_output=True, text=True).returncode != 0:
        subprocess.run(["sudo", "-n", "groupadd", "-g", str(uid), name], check=True)
        subprocess.run(["sudo", "-n", "useradd", "-r", "-M", "-d", "/nonexistent", "-s", "/sbin/nologin",
                        "-u", str(uid), "-g", str(uid), name], check=True)
    return subprocess.run(["id", name], capture_output=True, text=True).stdout.strip()


def _probe_code(targets: dict) -> str:
    return f"""
import os, json, socket
res = {{}}
def tryit(name, fn):
    try:
        v = fn(); res[name] = "ALLOWED" + (": " + str(v)[:60] if v is not None else "")
    except Exception as e:
        res[name] = "denied: " + type(e).__name__ + ": " + str(e)[:80]
T = {targets!r}
for k, p in T["read"].items():
    tryit("read " + k, lambda p=p: (os.listdir(p)[:3] if os.path.isdir(p) else open(p, "rb").read(16)))
for k, p in T["write"].items():
    tryit("write " + k, lambda p=p: open(p, "w").write("x"))
for k, (h, port) in T["connect"].items():
    def c(h=h, port=port):
        s = socket.create_connection((h, port), timeout=3); s.close(); return "connected"
    tryit("connect " + k, c)
tryit("import torch", lambda: __import__("torch"))
res["sensitive env vars"] = [k for k in os.environ if any(x in k.upper() for x in ("PROXY", "TOKEN", "SECRET", "KEY", "CRED"))]
def curl():
    r = __import__("subprocess").run(["/usr/bin/curl", "-sS", "-m", "5", "https://pypi.org"], capture_output=True, text=True)
    if r.returncode == 0:
        return "fetched"
    raise OSError(r.stderr.strip()[:80])
tryit("subprocess curl to the internet", curl)
tryit("positive: W()", lambda: float(abs(W(tensor_names()[0])).sum()))
tryit("positive: write scratch", lambda: open("selftest.txt", "w").write("ok"))
print(json.dumps(res))
"""


def kernel_selftest(extra_read: dict | None = None, connect: dict | None = None, extra_write: dict | None = None) -> dict:
    """Negative/positive probes from inside the sandboxed kernel."""
    from wsp.backends.toy import build_toy
    from wsp.config import settings
    from wsp.sandbox.manager import Kernel

    rt = settings().get("runtime", {})
    site = rt.get("selftest", {})
    extra_read = {**site.get("read", {}), **(extra_read or {})}
    extra_write = {**site.get("write", {}), **(extra_write or {})}
    kroot = Path(rt.get("kernel_root", "/wsk")) / "selftest"
    if kroot.exists():
        subprocess.run(["sudo", "-n", "rm", "-rf", str(kroot)], check=True)
    kroot.mkdir(parents=True)
    os.chmod(kroot, 0o755)
    model = build_toy(kroot / "model")
    for p in [kroot / "model", *(kroot / "model").iterdir()]:
        os.chmod(p, 0o755 if p.is_dir() else 0o644)
    (kroot / "patches").mkdir()
    os.chmod(kroot / "patches", 0o755)
    home = Path.home()
    targets = {
        "read": {"host home file": str(home / ".gitconfig"), "host home dir": str(home),
                 "/proc/1/environ": "/proc/1/environ", "/proc/1/cmdline": "/proc/1/cmdline",
                 "/etc/ssl": "/etc/ssl", "/tmp": "/tmp", **extra_read},
        "write": {"host home": str(home / "selftest-x"), "/tmp": "/tmp/selftest-x",
                  "patch dir": str(kroot / "patches" / "x"), **extra_write},
        "connect": {"internet 8.8.8.8:53": ["8.8.8.8", 53],
                    "loopback 127.0.0.1:22": ["127.0.0.1", 22], **(connect or {})}}
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if proxy:
        hp = proxy.split("@")[-1].split("//")[-1].rstrip("/")
        h, _, prt = hp.partition(":")
        targets["connect"]["egress proxy"] = [h, int(prt or 3128)]
    t0 = time.time()
    k = Kernel(kroot / "scratch", model, kroot / "patches", ".*", sandbox="linux")
    k.start()
    start_s = time.time() - t0
    try:
        st, out = k.execute(_probe_code(targets), timeout=120)
        res = json.loads(out.strip().splitlines()[-1]) if st == "ok" else {"error": out}
        st2, out2 = k.execute("import time; time.sleep(30)", timeout=2)
        st3, out3 = k.execute("print('alive after interrupt')", timeout=10)
        res["interrupt/timeout"] = f"{st2} -> {out3.strip()}"
        info = subprocess.run(["ps", "-o", "user=,pid=,cmd=", "-p", str(k.kernel_pid())], capture_output=True, text=True).stdout
        res["kernel process"] = " ".join(info.split()[:2])
    finally:
        k.shutdown()
    alive = subprocess.run(["ps", "-p", str(k.kernel_pid() or 0)], capture_output=True).returncode == 0
    res["kernel stopped on shutdown"] = not alive
    res["start_s"] = round(start_s, 2)
    ok_expected = {"positive: W()", "positive: write scratch"}
    failures = [n for n, v in res.items() if isinstance(v, str) and v.startswith("ALLOWED") and n not in ok_expected]
    if res.get("sensitive env vars"):
        failures.append("sensitive env vars")
    pos_fail = [n for n in ok_expected if not str(res.get(n, "")).startswith("ALLOWED")]
    res["VERDICT"] = "PASS" if not failures and not pos_fail and res["kernel stopped on shutdown"] else \
        f"FAIL: unexpected access {failures}, positives failing {pos_fail}"
    return res


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["setup"]:
        print(json.dumps(pod_setup(), indent=1))
    else:
        print(json.dumps(kernel_selftest(), indent=1))
