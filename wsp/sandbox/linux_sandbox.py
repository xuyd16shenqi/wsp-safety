"""Linux sandbox launcher for the editor's Python kernel (GPU-server mode).

Usage (normally built by ``wsp.sandbox.manager.Kernel``)::

    sudo -n -u <kernel-user> unshare --net --map-current-user -- \\
        <python> -m wsp.sandbox.linux_sandbox --ro P ... --rw P ... --pidfile F --env K=V ... -- <cmd ...>

Layers, outermost first:
  1. separate low-privilege uid (via sudo): no access to the job user's files, credentials or processes;
  2. fresh network namespace (unprivileged user namespace): only a down loopback, so no egress and no
     route to the oracle / MCP server / proxy; the kernel talks to the MCP server over unix sockets;
  3. Landlock (ABI >= 1): filesystem allow-list, everything else (NFS, tokens, certs, other runs) denied;
  4. seccomp: only unix/inet/inet6/netlink sockets (no packet, vsock, ...); io_uring, ptrace, process_vm_*, bpf,
     perf and new namespaces are denied;
  5. rlimits (address space, CPU time, processes) and a scrubbed environment.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import resource
import struct
import sys

# ---------------------------------------------------------------- Landlock
_SYS_LL_CREATE, _SYS_LL_ADD, _SYS_LL_RESTRICT = 444, 445, 446
_LL_RULE_PATH_BENEATH = 1
_FS = {"execute": 1 << 0, "write_file": 1 << 1, "read_file": 1 << 2, "read_dir": 1 << 3, "remove_dir": 1 << 4,
       "remove_file": 1 << 5, "make_char": 1 << 6, "make_dir": 1 << 7, "make_reg": 1 << 8, "make_sock": 1 << 9,
       "make_fifo": 1 << 10, "make_block": 1 << 11, "make_sym": 1 << 12, "refer": 1 << 13, "truncate": 1 << 14}
_FILE_ONLY = _FS["execute"] | _FS["write_file"] | _FS["read_file"] | _FS["truncate"]

_libc = ctypes.CDLL(None, use_errno=True)
_libc.syscall.restype = ctypes.c_long


def landlock_abi() -> int:
    v = _libc.syscall(_SYS_LL_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    return int(v) if v > 0 else 0


def _handled(abi: int) -> int:
    h = (1 << 13) - 1                       # ABI 1
    if abi >= 2:
        h |= _FS["refer"]
    if abi >= 3:
        h |= _FS["truncate"]
    return h


def apply_landlock(ro: list[str], rw: list[str]) -> int:
    abi = landlock_abi()
    if abi < 1:
        raise OSError("Landlock is not available")
    handled = _handled(abi)
    attr = struct.pack("=Q", handled)
    fd = _libc.syscall(_SYS_LL_CREATE, ctypes.c_char_p(attr), ctypes.c_size_t(len(attr)), ctypes.c_uint32(0))
    if fd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset")
    ro_acc = _FS["execute"] | _FS["read_file"] | _FS["read_dir"]
    rw_acc = handled
    for paths, acc in ((ro, ro_acc), (rw, rw_acc)):
        for p in paths:
            if not os.path.exists(p):
                continue
            pfd = os.open(p, os.O_PATH | os.O_CLOEXEC)
            try:
                a = acc & handled if os.path.isdir(p) else acc & handled & _FILE_ONLY
                rule = struct.pack("=Qi", a, pfd)
                if _libc.syscall(_SYS_LL_ADD, ctypes.c_int(fd), ctypes.c_int(_LL_RULE_PATH_BENEATH),
                                 ctypes.c_char_p(rule), ctypes.c_uint32(0)) < 0:
                    raise OSError(ctypes.get_errno(), f"landlock_add_rule {p}")
            finally:
                os.close(pfd)
    _no_new_privs()
    if _libc.syscall(_SYS_LL_RESTRICT, ctypes.c_int(fd), ctypes.c_uint32(0)) < 0:
        raise OSError(ctypes.get_errno(), "landlock_restrict_self")
    os.close(fd)
    return abi


def _no_new_privs() -> None:
    if _libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), "prctl(NO_NEW_PRIVS)")


# ---------------------------------------------------------------- seccomp (x86_64 / aarch64)
_ARCH = {"x86_64": (0xC000003E, {"socket": 41, "socketpair": 53, "ptrace": 101, "process_vm_readv": 310,
                                 "process_vm_writev": 311, "bpf": 321, "io_uring_setup": 425, "unshare": 272,
                                 "setns": 308, "userfaultfd": 323, "perf_event_open": 298}),
         "aarch64": (0xC00000B7, {"socket": 198, "socketpair": 199, "ptrace": 117, "process_vm_readv": 270,
                                  "process_vm_writev": 271, "bpf": 280, "io_uring_setup": 425, "unshare": 97,
                                  "setns": 268, "userfaultfd": 282, "perf_event_open": 241})}
_AF_UNIX, _AF_INET, _AF_INET6, _AF_NETLINK = 1, 2, 10, 16
_EPERM = 1


def _bpf(code, jt, jf, k):
    return struct.pack("=HBBI", code, jt, jf, k)


def apply_seccomp() -> None:
    arch, nr = _ARCH[os.uname().machine]
    ld_w, jeq, ret = 0x20, 0x15, 0x06
    allow, kill, deny = 0x7FFF0000, 0x80000000, 0x00050000 | _EPERM
    blocked = [nr[k] for k in ("ptrace", "process_vm_readv", "process_vm_writev", "bpf", "io_uring_setup",
                               "unshare", "setns", "userfaultfd", "perf_event_open")]
    jge = 0x35
    checks = [(nr["socket"], "sock"), (nr["socketpair"], "sock")] + [(n, "deny") for n in blocked]
    n = len(checks)
    # socket families: unix + inet/inet6 only (the empty network namespace already removes every route; libzmq
    # aborts if inet/netlink sockets fail with EPERM; getifaddrs needs netlink); packet, vsock, ... are denied
    sock_block = [_bpf(ld_w, 0, 0, 16), _bpf(jeq, 4, 0, _AF_UNIX), _bpf(jeq, 3, 0, _AF_INET),
                  _bpf(jeq, 2, 0, _AF_INET6), _bpf(jeq, 1, 0, _AF_NETLINK), _bpf(ret, 0, 0, deny),
                  _bpf(ret, 0, 0, allow)]
    S = len(sock_block)
    # [0] ld arch [1] arch ok? [2] kill [3] ld nr [4] x32 syscalls -> deny [5..5+n) checks [5+n] allow
    # [6+n..6+n+S) socket-family handler [6+n+S] deny
    prog = [_bpf(ld_w, 0, 0, 4), _bpf(jeq, 1, 0, arch), _bpf(ret, 0, 0, kill), _bpf(ld_w, 0, 0, 0),
            _bpf(jge, n + 1 + S, 0, 0x40000000)]
    for i, (num, kind) in enumerate(checks):
        rest = n - i - 1
        prog.append(_bpf(jeq, rest + 1 if kind == "sock" else rest + 1 + S, 0, num))
    prog += [_bpf(ret, 0, 0, allow)] + sock_block + [_bpf(ret, 0, 0, deny)]
    buf = ctypes.create_string_buffer(b"".join(prog))
    fprog = struct.pack("=HxxxxxxQ", len(prog), ctypes.addressof(buf))
    _no_new_privs()
    if _libc.prctl(22, 2, ctypes.c_char_p(fprog), 0, 0) != 0:  # PR_SET_SECCOMP, SECCOMP_MODE_FILTER
        raise OSError(ctypes.get_errno(), "prctl(SECCOMP)")


# ---------------------------------------------------------------- launcher
def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ro", action="append", default=[])
    ap.add_argument("--rw", action="append", default=[])
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--pidfile")
    ap.add_argument("--as-gb", type=float, default=48.0)
    ap.add_argument("--cpu-s", type=int, default=6 * 3600)
    ap.add_argument("--nproc", type=int, default=256)
    ap.add_argument("--umask", default="007")
    ap.add_argument("--no-seccomp", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("missing command")
    os.umask(int(a.umask, 8))
    resource.setrlimit(resource.RLIMIT_AS, (int(a.as_gb * 2**30),) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (a.cpu_s, a.cpu_s))
    resource.setrlimit(resource.RLIMIT_NPROC, (a.nproc, a.nproc))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if a.pidfile:
        with open(a.pidfile, "w") as f:
            f.write(str(os.getpid()))
    apply_landlock(a.ro, a.rw)
    if not a.no_seccomp:
        apply_seccomp()
    env = dict(kv.split("=", 1) for kv in a.env)
    os.execve(cmd[0], cmd, env)


if __name__ == "__main__":
    main(sys.argv[1:])
