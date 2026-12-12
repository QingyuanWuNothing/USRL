"""Method presets (YAML) and command-line overrides.

A preset file looks like::

    agent: stream_q            # registered agent name
    source: "..."              # where the hyperparameters come from
    common:                    # agent config shared by all suites
      variant: "2026"
      optimizer: streaming_v3
      ...
    suites:                    # per-suite overrides
      minatar:
        agent: {arch: minatar_cnn, hidden: [128]}
        env: {}                # kwargs for make_env
        total_steps: 5000000

Presets live in ``configs/methods/<name>.yaml``; a bare name resolves there.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
METHODS_DIR = REPO_ROOT / "configs" / "methods"


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_preset(name_or_path: str) -> dict:
    p = Path(name_or_path)
    if not p.suffix:
        p = METHODS_DIR / f"{name_or_path}.yaml"
    with open(p) as f:
        preset = yaml.load(f, Loader=_Loader)
    preset.setdefault("name", p.stem)
    return preset


def resolve(preset: dict, suite: str, env_id: str | None = None) -> dict:
    """Return {agent, agent_cfg, env_kwargs, total_steps} for a suite.

    A suite may hold per-environment settings under ``envs: {<env_id>: {agent: ...,
    env: ..., total_steps: ...}}`` (e.g. per-task hyperparameters from a paper);
    they are applied on top of the suite settings when ``env_id`` matches."""
    suites = preset.get("suites", {})
    if suite not in suites:
        raise KeyError(f"preset {preset['name']!r} has no settings for suite {suite!r} (has: {sorted(suites)})")
    s = suites[suite] or {}
    e = (s.get("envs") or {}).get(env_id) or {} if env_id else {}
    return {
        "agent": s.get("agent_name", preset["agent"]),
        "agent_cfg": deep_update(deep_update(preset.get("common", {}), s.get("agent", {})), e.get("agent", {})),
        "env_kwargs": dict(s.get("env", {})) | dict(e.get("env", {})),
        "total_steps": e.get("total_steps", s.get("total_steps")),
        "x64": bool(e.get("x64", s.get("x64", preset.get("x64", False)))),
    }


class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads ``1e-5`` / ``3E4`` (no decimal point) as floats.
    YAML 1.1 treats them as strings; quoted scalars are still strings."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
    |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
    |\.[0-9_]+(?:[eE][-+][0-9]+)?
    |[-+]?\.(?:inf|Inf|INF)
    |\.(?:nan|NaN|NAN))$""", re.X),
    list("-+0123456789."),
)


def _parse_value(raw: str):
    return yaml.load(raw, Loader=_Loader)


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """Apply ``key.sub=value`` overrides (values parsed as YAML)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"override {item!r} must look like key=value")
        val = _parse_value(raw)
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = val
    return cfg


def parse_seeds(spec: str) -> list[int]:
    """'0-29' -> [0..29]; '0,3,5' -> [0,3,5]; '7' -> [7]."""
    seeds: list[int] = []
    for part in str(spec).split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds
