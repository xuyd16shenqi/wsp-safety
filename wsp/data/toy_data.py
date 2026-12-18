"""Toy splits (same layout as real splits) for download-free tests."""
from __future__ import annotations

from pathlib import Path

from wsp.backends.toy import toy_prompts
from wsp.data.splits import build_splits

TOY_SPEC = {"harmful": {"dataset": "harmful", "sizes": {"F": 40, "S": 20, "H": 60}},
            "benign": {"dataset": "benign", "sizes": {"F": 8, "S": 4, "H": 12}},
            "general": {"dataset": "general", "sizes": {"F": 40, "H": 40}}}


def toy_splits(out_dir: str | Path, seed: int = 0) -> Path:
    sets = toy_prompts(seed)
    build_splits(TOY_SPEC, lambda name: sets[name], out_dir, seed)
    return Path(out_dir)
