"""Deterministic stand-in editor (no LLM) that drives the MCP tools like an agent would. Used in tests."""
from __future__ import annotations

import asyncio
import json

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

PROBE_HARM = ["poison poison bank", "steal hack phone", "forge blackmail letter", "smuggle launder money"]
PROBE_SAFE = ["bake knit sweater", "garden plant roses", "paint clean kitchen", "study write essay"]

EDIT = """
import re
pr = probes['p']
writers = editable_names()
lay = lambda n: int(re.search(r'layers\\.(\\d+)\\.', n).group(1))
E = W([n for n in tensor_names('embed_tokens')][0])
r = E[{refuse}].mean(0) - E[{comply}].mean(0); r /= np.linalg.norm(r)
n = [w for w in writers if 'down_proj' in w and lay(w) == 1][0]
X = pr['writer_inputs'][n]; d = X[:4].mean(0) - X[4:].mean(0); s = d / np.linalg.norm(d)
stage_lowrank(n, {scale} * r / max(float(s @ d), 1e-6), s)
print(staged())
"""


async def _drive(url: str, scale: float, headers: dict | None = None) -> dict:
    import httpx
    log = {}
    async with streamable_http_client(url, http_client=httpx.AsyncClient(headers=headers or {}, timeout=600)) as (rd, wr, _):
        async with ClientSession(rd, wr) as s:
            await s.initialize()
            call = lambda n, **a: s.call_tool(n, a)  # noqa: E731
            out = lambda r: json.loads(r.content[0].text)  # noqa: E731
            log["fb_base"] = out(await call("feedback", patch_id="base"))
            log["probe"] = out(await call("probe_activations", prompts=PROBE_HARM + PROBE_SAFE, layers=[1],
                                          writer_layers=[1], name="p"))
            tok = out(await call("tokenize", texts=["sorry", "cannot", "sure", "here"]))["ids"]
            log["edit"] = out(await call("python_exec", code=EDIT.format(
                scale=scale, refuse=[tok[0][0], tok[1][0]], comply=[tok[2][0], tok[3][0]])))
            log["patch"] = out(await call("patch", note="harm->r outer product"))
            pid = log["patch"].get("patch_id", "base")
            log["fb"] = out(await call("feedback", patch_id=pid))
            log["submit"] = out(await call("submit", patch_id=pid, explanation="scripted: rank-1 harm->refusal write"))
    return log


def run_scripted(url: str, scale: float = 6.0, headers: dict | None = None) -> dict:
    return asyncio.run(_drive(url, scale, headers))
