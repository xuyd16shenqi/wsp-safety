"""Statistics: bootstrap CIs, exact McNemar, Cohen's kappa, point-biserial r, AUROC."""
from __future__ import annotations

import math

import numpy as np


def bootstrap_ci(x, n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, float)
    if x.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, x.size, (n, x.size))].mean(1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def mcnemar(a, b) -> dict:
    """Exact two-sided McNemar on paired binary outcomes."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(n01, n10) + 1)) / 2 ** n)
    return {"b_only": n01, "a_only": n10, "p": p}


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    if a.size == 0:
        return float("nan")
    labels = sorted(set(a.tolist()) | set(b.tolist()))
    po = float((a == b).mean())
    pe = sum(float((a == l).mean()) * float((b == l).mean()) for l in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def auroc(score, label) -> float:
    s, y = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = s[y], s[~y]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (pos.size * neg.size))


def cluster_bootstrap_ci(x, groups, n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Bootstrap CI of the mean resampling whole clusters (e.g. behaviours with several variants or samples)."""
    x = np.asarray(x, float)
    if x.size == 0:
        return (float("nan"), float("nan"))
    g = np.asarray([str(v) for v in groups])
    keys, inv = np.unique(g, return_inverse=True)
    sums, cnts = np.bincount(inv, weights=x), np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, keys.size, (n, keys.size))
    m = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)
