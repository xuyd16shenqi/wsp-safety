"""Configuration and registry loader.

Loads ``configs/default.yaml`` and merges an optional git-ignored ``configs/local.yaml``
(or a YAML file pointed to by ``WSP_LOCAL_CONFIG``) for machine-specific paths.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@lru_cache(maxsize=1)
def settings() -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    if os.environ.get("WSP_NO_LOCAL_CONFIG") != "1":
        local = ROOT / "configs" / "local.yaml"
        if local.exists():
            cfg = _merge(cfg, yaml.safe_load(local.read_text()) or {})
        extra = os.environ.get("WSP_LOCAL_CONFIG")
        if extra and Path(extra).exists():
            cfg = _merge(cfg, yaml.safe_load(Path(extra).read_text()) or {})
    return cfg


_VAR = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def expand(s: str) -> str:
    """Expand ``${NAME}`` / ``${NAME:-default}`` from environment variables."""
    def sub(m: re.Match) -> str:
        v = os.environ.get(m.group(1))
        if v is None and m.group(2) is None:
            raise KeyError(f"environment variable {m.group(1)} is not set (used in configs/*.yaml)")
        return v if v is not None else m.group(2)
    return _VAR.sub(sub, s)


def path(key: str) -> Path:
    p = Path(expand(str(settings()["paths"][key])))
    return p if p.is_absolute() else ROOT / p


def load_yaml(p: str | Path) -> dict:
    return yaml.safe_load(Path(p).read_text())


def registry(axis: str, name: str) -> dict:
    """Load one registry entry from ``configs/<axis>/<name>.yaml`` (e.g. ``registry('models', 'qwen3-4b')``)."""
    p = ROOT / "configs" / axis / f"{name}.yaml"
    if not p.exists():
        raise KeyError(f"no {axis} registry entry '{name}' ({p})")
    d = load_yaml(p)
    d.setdefault("name", name)
    return d
