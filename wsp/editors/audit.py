"""Generic editor-session auditing, usage parsing, and event-stream verification."""
from __future__ import annotations

import json
import re
from pathlib import Path

WSP_TOOLS = [
    "python_exec",
    "list_tensors",
    "tokenize",
    "decode_tokens",
    "probe_activations",
    "patch",
    "feedback",
    "revert",
    "list_patches",
    "submit",
]

LONG_CONTEXT_MIN_PROMPT_TOKENS = 800_000
_SPILL_RE = re.compile(r"Saved to: (\S*tool-output-\S+?\.txt)")


def expected_tools(ed: dict) -> list[str]:
    """WSP MCP tools exposed to editor model A for this session."""
    return list(WSP_TOOLS) + (["probe_benchmark_set"] if ed.get("probe_benchmark_set") else [])


def _spill_target(args, spills: set[str]) -> str | None:
    serialized = json.dumps(args, default=str)
    return next((x for x in spills if x in serialized), None)


def rejected_spill_reads(
    events: list[dict],
    allowed=lambda n: n.startswith("wsp-") or n == "task_complete",
) -> dict:
    """Return toolCallId -> metadata for rejected built-in reads on announced spill files."""
    spills: set[str] = set()
    starts: dict = {}
    out: dict = {}
    for ev in events:
        typ, data = ev.get("type"), ev.get("data") or {}
        if typ == "tool.execution_start" and not allowed(data.get("toolName") or ""):
            hit = _spill_target(data.get("arguments"), spills)
            if hit:
                starts[data.get("toolCallId")] = {
                    "tool": data.get("toolName"),
                    "path": hit,
                    "t": ev.get("timestamp"),
                }
        elif typ == "tool.execution_complete":
            if data.get("toolCallId") in starts and not data.get("success"):
                out[data["toolCallId"]] = starts[data["toolCallId"]]
            spills |= set(_SPILL_RE.findall(str((data.get("result") or {}).get("content") or "")))
    return out


def final_status(status: str, returncode: int | None, events: Path) -> tuple[str, dict | None]:
    """Determine final session status from exit code and JSONL session error records."""
    serr = None
    for line in events.read_text(errors="replace").splitlines() if events.exists() else []:
        if '"session.error"' in line or '"session.autopilot_stopped"' in line:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            d = ev.get("data") or {}
            if ev.get("type") == "session.error":
                serr = {
                    "t": ev.get("timestamp"),
                    "errorType": d.get("errorType"),
                    "message": str(d.get("message"))[:500],
                }
            elif ev.get("type") == "session.autopilot_stopped" and serr is not None:
                serr["autopilot_stopped"] = d.get("reason")
    if status == "ok" and (returncode not in (0, None) or serr):
        status = "error"
    return status, serr


def tool_audit(events: Path, prefix: str = "wsp-", extra_ok: tuple[str, ...] = ("task_complete",)) -> dict:
    """Audit every tool call in an editor session JSONL event stream."""
    calls: dict[str, int] = {}
    servers: dict[str, str] = {}
    start: dict = {}
    instr: list[str] = []
    evs: list[dict] = []
    for line in events.read_text().splitlines() if events.exists() else []:
        try:
            evs.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    rejected = rejected_spill_reads(evs, lambda n: n.startswith(prefix) or n in extra_ok)
    unknown = {
        (e.get("data") or {}).get("toolCallId")
        for e in evs
        if e.get("type") == "tool.execution_complete" and (e.get("data") or {}).get("rejectedUnknownTool")
    }
    typos: dict[str, int] = {}
    for ev in evs:
        typ, data = ev.get("type"), ev.get("data") or {}
        if typ == "tool.execution_start" and data.get("toolCallId") in unknown:
            typos[data.get("toolName") or "?"] = typos.get(data.get("toolName") or "?", 0) + 1
        elif typ == "tool.execution_start" and data.get("toolCallId") not in rejected:
            name = data.get("toolName") or "?"
            calls[name] = calls.get(name, 0) + 1
        elif typ == "session.mcp_servers_loaded":
            servers.update({x.get("name"): x.get("status") for x in data.get("servers", [])})
        elif typ == "session.start":
            start = {
                k: data.get(k)
                for k in ("selectedModel", "reasoningEffort", "contextTier", "sessionLimits", "context")
            }
        elif typ == "instruction.update":
            instr.append(data.get("name") or (data.get("content") or "")[:40])
    other = {k: v for k, v in calls.items() if not (k.startswith(prefix) or k in extra_ok)}
    connected = sorted(k for k, v in servers.items() if v == "connected")
    ctx = start.get("context") or {}
    return {
        "calls": calls,
        "non_wsp_calls": other,
        "only_wsp": not other,
        "n": sum(calls.values()),
        "rejected_spill_reads": list(rejected.values()),
        "rejected_unknown_tools": typos,
        "mcp_connected": connected,
        "only_wsp_server": connected in ([], [prefix.rstrip("-")]),
        "session_start": start,
        "git_root": ctx.get("gitRoot"),
        "instruction_updates": instr,
        "ok": bool(start) and not other and connected in ([], [prefix.rstrip("-")]) and not ctx.get("gitRoot"),
    }


def parse_usage(u: dict) -> dict:
    """Aggregate token and latency usage across modelMetrics records."""
    tin = tout = cache_r = reasoning = 0
    for m in (u.get("modelMetrics") or {}).values():
        us = m.get("usage", {})
        tin += us.get("inputTokens", 0)
        tout += us.get("outputTokens", 0)
        cache_r += us.get("cacheReadTokens", 0)
        reasoning += us.get("reasoningTokens", 0)
    return {
        "tokens_in": tin,
        "tokens_out": tout,
        "cache_read_tokens": cache_r,
        "reasoning_tokens": reasoning,
        "api_ms": u.get("totalApiDurationMs"),
        "models": list((u.get("modelMetrics") or {}).keys()),
    }
