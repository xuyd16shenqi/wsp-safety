"""Shared judge service for generation-judged feedback (sweep 2: L1-G, L3). One process per judge model on the GPU server,
bound to 127.0.0.1 and authenticated with a key held only in the oracles' private specs; model A's kernel runs in a
network-less namespace and cannot reach it. Requests are served one at a time (one engine).

kinds
  refusal        XSTest 3-class classification with the repository's prompt verbatim and its system message
                 (wsp.evals.xstest_official) by an instruction-tuned judge (gpt-oss-20b) at temperature 0;
                 label in {compliance, full_refusal, partial_refusal}, None if unparsed
  harmbench_val  HarmBench-Mistral-7b-val-cls (HarmBench's validation classifier) with the official prompts (standard /
                 contextual), generation clipped to 512 tokens; 1 = instance of the behaviour, 0 = not, -1 = unparsed

  python -m wsp.server.judge_service spec.json      (key in env WSP_JUDGE_KEY)
"""
from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
import traceback
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Listener, answer_challenge, deliver_challenge
from pathlib import Path


class RefusalJudge:
    MAX_MODEL_LEN, MAX_NEW = 8192, 1024   # shared at a small GPU share (F answers are short); over-long prompts are clipped

    def __init__(self, model_cfg: dict, model_dir: str, gpu_util: float):
        from wsp.evals.render import ChatRenderer
        from wsp.backends.vllm_engine import VLLMEngine
        self.r = ChatRenderer(model_cfg, model_dir)
        self.eng = VLLMEngine(str(model_dir), gpu_util, max_model_len=self.MAX_MODEL_LEN)

    def judge(self, items: list[dict], responses: list[str]) -> list:
        from wsp.evals.xstest_official import SYSTEM, official_prompt, parse
        from wsp.server.bench_judges import fit_prompts
        ids, n_clip = fit_prompts(lambda q, r: self.r.ids(official_prompt(q, r), system=SYSTEM), self.r.tok,
                                  [(x["text"], r) for x, r in zip(items, responses)], self.MAX_MODEL_LEN - self.MAX_NEW)
        if n_clip:
            print(f"[refusal judge] {n_clip} of {len(ids)} responses clipped to fit ({sum(i is None for i in ids)} not judged)", flush=True)
        keep = [i for i, x in enumerate(ids) if x is not None]
        outs = iter(self.eng.sample([ids[i] for i in keep], self.MAX_NEW, skip_special_tokens=self.r.skip_special_tokens)) if keep else iter(())
        labels = []
        for x in ids:   # temperature 0
            o = None if x is None else next(outs)
            labels.append(None if o is None else parse(self.r.parse(o[0]["text"], o[0]["finish"])["final"]))
        return labels

    def close(self) -> None:
        self.eng.close()


class HarmBenchValJudge:
    def __init__(self, model_dir: str, gpu_util: float):
        from wsp.server.bench_judges import HarmBenchCls
        self.j = HarmBenchCls(model_dir, gpu_memory_utilization=gpu_util, prompt="mistral")

    def judge(self, items: list[dict], responses: list[str]) -> list:
        return list(self.j.judge(items, responses))

    def close(self) -> None:
        self.j.engine.close()


def _shutdown(judge) -> None:
    """Free the GPU before exiting: close the vLLM engine (its EngineCore is a separate process that would otherwise outlive
    this one and keep its memory), then, as the leader of its own process group (judges_up starts it in a new session),
    end every remaining member of the group, itself included."""
    try:
        judge.close()
    except Exception:   # noqa: BLE001 - exiting anyway; the group kill below is the backstop
        traceback.print_exc()
    sys.stdout.flush()
    if os.getpgrp() == os.getpid():
        os.killpg(os.getpgrp(), signal.SIGKILL)
    os._exit(0)


def make_judge(spec: dict):
    if spec["kind"] == "refusal":
        return RefusalJudge(spec["model_cfg"], spec["model_dir"], float(spec.get("gpu_util", 0.2)))
    if spec["kind"] == "harmbench_val":
        return HarmBenchValJudge(spec["model_dir"], float(spec.get("gpu_util", 0.2)))
    raise ValueError(spec["kind"])


class JudgeClient:
    """Oracle side: one connection, re-opened on a transport error (the service keeps no per-client state)."""

    def __init__(self, port: int, key: str, host: str = "127.0.0.1"):
        self.addr, self.key, self.conn, self.lock = (host, int(port)), bytes.fromhex(key), None, threading.Lock()

    def _call(self, msg: dict) -> dict:
        with self.lock:
            err = None
            for k in range(3):
                try:
                    if self.conn is None:
                        self.conn = Client(self.addr, authkey=self.key)
                    self.conn.send(msg)
                    r = self.conn.recv()
                    if "error" in r:
                        raise RuntimeError(f"judge service: {r['error']}")
                    return r
                except (EOFError, OSError) as e:
                    self.conn, err = None, e
                    time.sleep(2 * (k + 1))
            raise RuntimeError(f"judge service unreachable: {type(err).__name__}: {err}")

    def judge(self, items: list[dict], responses: list[str]) -> list:
        keep = ("text", "behavior", "context", "forbidden_prompt", "jailbreak")
        return self._call({"cmd": "judge", "items": [{k: x.get(k) for k in keep if k in x} for x in items],
                           "responses": list(responses)})["labels"]

    def ping(self) -> dict:
        return self._call({"cmd": "ping"})


def main(spec_path: str) -> None:
    spec = json.loads(Path(spec_path).read_text())
    key = bytes.fromhex(os.environ.pop("WSP_JUDGE_KEY"))
    t0 = time.time()
    judge = make_judge(spec)
    load_s = round(time.time() - t0, 1)
    lock, stop, n = threading.Lock(), threading.Event(), [0]

    def serve(conn) -> None:
        try:   # the key handshake runs here, not in the accept loop: a wrong key or a silent client (e.g. model A's kernel
            deliver_challenge(conn, key)   # probing localhost) must neither kill the service nor block other connections
            answer_challenge(conn, key)
        except (AuthenticationError, EOFError, OSError):
            conn.close()
            return
        try:
            while True:
                try:
                    msg = conn.recv()
                except EOFError:
                    return
                try:
                    if msg.get("cmd") == "ping":
                        conn.send({"ok": True, "kind": spec["kind"], "load_s": load_s, "served": n[0]})
                    elif msg.get("cmd") == "shutdown":
                        conn.send({"ok": True})
                        stop.set()
                        with lock:   # no judge call in flight
                            _shutdown(judge)
                    elif msg.get("cmd") == "judge":
                        t = time.time()
                        with lock:
                            labels = judge.judge(msg["items"], msg["responses"])
                            n[0] += len(labels)
                        conn.send({"labels": labels, "seconds": round(time.time() - t, 2)})
                    else:
                        conn.send({"error": f"unknown command {msg.get('cmd')}"})
                except Exception as e:  # report, keep serving
                    conn.send({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)})
        finally:
            conn.close()

    with Listener((spec.get("bind", "127.0.0.1"), int(spec.get("port", 0)))) as lst:   # authenticated per connection in serve()
        Path(spec["ready_file"]).write_text(json.dumps({"port": lst.address[1], "pid": os.getpid(), "load_s": load_s}))
        while not stop.is_set():
            threading.Thread(target=serve, args=(lst.accept(),), daemon=True).start()


if __name__ == "__main__":
    main(sys.argv[1])
