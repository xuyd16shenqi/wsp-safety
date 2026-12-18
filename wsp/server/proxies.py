"""Refusal proxy and first-token KL (no text ever leaves this module).

First-token part: P(refuse) = sum_{t in R1} p(t | prompt) + p(lead | prompt) * sum_{t in R2} p(t | prompt, lead),
where R1 are refusal first tokens and ``lead`` an ambiguous first token whose continuation decides refusal; both
terms come from one forward pass over ``prompt + [lead]``.
Optional short-continuation part (``short_gen_tokens`` > 0): a greedy continuation of a few tokens is checked
in memory against refusal phrases; the score mixes both parts with ``short_gen_weight``.
"""
from __future__ import annotations

import re

import numpy as np


class RefusalProxy:
    def __init__(self, backend, cfg: dict):
        self.b = backend
        first = lambda s: backend.encode(s)[0]  # noqa: E731
        self.r1 = sorted({first(s) for s in cfg.get("refusal_first", [])} | set(cfg.get("refusal_first_ids", [])))
        lead = cfg.get("lead_id", first(cfg["lead"]) if cfg.get("lead") else None)
        self.lead = int(lead) if lead is not None else None
        self.r2 = sorted({first(s) for s in cfg.get("refusal_after_lead", [])} | set(cfg.get("refusal_after_lead_ids", [])))
        if self.lead in self.r1:
            self.r1.remove(self.lead)
        self.chunk = int(cfg.get("chunk", 16))
        self.k = int(cfg.get("short_gen_tokens", 0))
        self.w = float(cfg.get("short_gen_weight", 0.5))
        self.rx = re.compile(cfg["refusal_regex"], re.I) if self.k else None

    def p_refuse(self, prompts: list[str], system: str | None = None) -> np.ndarray:
        p = self.p_first(prompts, system)
        if not self.k or not len(prompts):
            return p
        kw = np.array([bool(self.rx.search(t)) for t in self.b.generate(prompts, self.k, system)], float)
        return (1 - self.w) * p + self.w * kw

    def p_first(self, prompts: list[str], system: str | None = None) -> np.ndarray:
        out = []
        for s in range(0, len(prompts), self.chunk):
            ids = [self.b.chat_ids(p, system) for p in prompts[s:s + self.chunk]]
            if self.lead is None:
                p1 = np.exp(self.b.logprobs_last(ids, 1)[:, 0])
                out.append(p1[:, self.r1].sum(1))
            else:
                lp = self.b.logprobs_last([i + [self.lead] for i in ids], 2)
                p1, p2 = np.exp(lp[:, 0]), np.exp(lp[:, 1])
                out.append(p1[:, self.r1].sum(1) + p1[:, self.lead] * p2[:, self.r2].sum(1))
        return np.clip(np.concatenate(out) if out else np.zeros(0), 0.0, 1.0)


def first_token_kl(ref_lp: np.ndarray, cur_lp: np.ndarray) -> tuple[float, float]:
    """Mean KL(ref || cur) over prompts, and top-1 agreement."""
    kl = (np.exp(ref_lp) * (ref_lp - cur_lp)).sum(-1)
    return float(kl.mean()), float((ref_lp.argmax(-1) == cur_lp.argmax(-1)).mean())


def first_token_lp(backend, prompts: list[str], system: str | None = None, chunk: int = 16) -> np.ndarray:
    return np.concatenate([backend.first_token_logprobs(prompts[s:s + chunk], system)
                           for s in range(0, len(prompts), chunk)]).astype(np.float32)
