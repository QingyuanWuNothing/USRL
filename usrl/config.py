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


def num(x):
    """A numeric setting as a float, or unchanged when it is a traced per-lane value
    (see ``split_variants``)."""
    return x if hasattr(x, "aval") else float(x)


def _leaves(cfg: dict, prefix=()) -> dict:
    out = {}
    for k, v in cfg.items():
        if isinstance(v, dict):
            out.update(_leaves(v, prefix + (k,)))
        else:
            out[prefix + (k,)] = v
    return out


def split_variants(cfgs: list[dict]) -> tuple[list[tuple], list[list[float]]]:
    """Find what differs between configurations that are to share one compiled program.

    Returns (paths, table): ``paths`` are the nested keys whose values differ and
    ``table[i]`` holds configuration i's values for them.  Only float settings may
    differ: they become per-lane inputs of the program.  Anything else (network sizes,
    names, switches, integers) changes the program itself and raises ``ValueError``."""
    flat = [_leaves(c) for c in cfgs]
    if any(f.keys() != flat[0].keys() for f in flat):
        raise ValueError("variants must set the same configuration keys")
    paths = [k for k in flat[0] if any(f[k] != flat[0][k] for f in flat)]
    for k in paths:
        values = [f[k] for f in flat]
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)
        if not numeric or not any(isinstance(v, float) for v in values):
            raise ValueError(f"{'.'.join(k)} = {values} cannot vary inside one job: only float settings can; "
                             "run these configurations as separate jobs")
        if len({(v > 0) - (v < 0) for v in values}) > 1:   # 0 commonly switches a feature off
            raise ValueError(f"{'.'.join(k)} = {values} cannot vary inside one job: the values differ in sign "
                             "or in being zero, which can switch a feature on or off; run them as separate jobs")
    return paths, [[float(f[k]) for k in paths] for f in flat]


# Only settings consumed as JAX arithmetic may become per-lane values.
# Initializer settings and options used by Python branching need separate programs.
_LANE_SETTINGS = {
    "gamma", "lamda", "epsilon_start", "epsilon_end", "exploration_fraction",
    "entropy_coeff", "entropy_beta", "lr", "h_lr", "fsd_beta", "fsd_eps", "beta_reg",
    "v_min", "v_max", "noise_std", "alpha0", "reward_center_eta", "popart_beta",
    "popart_eps", "obs_clip", "reward_clip",
}
_LANE_OPERATOR_PATHS = {
    ("lr",), ("gamma",), ("lamda",), ("inner", "beta"), ("inner", "eps"),
    ("outer", "beta"), ("outer", "eps"), ("glob", "eta"), ("glob", "floor"),
    ("glob", "kappa"),
}


def _check_lane_path(path: tuple, resolved: dict, problem: str):
    settings = _LANE_SETTINGS
    if resolved["agent_name"] in {"dqn", "ppo", "sac", "random"}:
        settings = {"gamma", "obs_clip", "reward_clip"}
    section, *keys = path
    scalar = len(keys) == 1 and keys[0] in settings
    operator = len(keys) >= 2 and (keys[0] == "optimizer_kwargs" or keys[0].endswith("_optimizer_kwargs"))
    if section != "agent" or not (scalar or (operator and tuple(keys[1:]) in _LANE_OPERATOR_PATHS)):
        raise ValueError(f"{'.'.join(path)} {problem}")
    if keys == ["popart_beta"] and resolved["agent"]["popart_beta"] < 0:
        raise ValueError(f"negative popart_beta disables PopArt, so it {problem}")


def agent_variants(resolved: list[dict]):
    """Return traceable agent paths and lane values for both the runner and the sweep."""
    paths, table = split_variants(resolved)
    for path in paths:
        _check_lane_path(path, resolved[0], "cannot vary inside one job; run these configurations separately")
    return [path[1:] for path in paths], table


def runtime_inputs(keys: list[str], resolved: list[dict], strict: bool = True):
    """Agent paths and per-configuration values of the settings named by ``keys`` (such as
    ``agent.lamda``) that are to be inputs of the compiled program instead of constants in
    it.  A setting that is absent, zero, or not usable as an input raises ``ValueError``,
    or is left out when ``strict`` is false."""
    paths, table = [], [[] for _ in resolved]
    for key in keys:
        path = tuple(key.split("."))
        try:
            values = [_leaves(r).get(path) for r in resolved]
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or v == 0 for v in values):
                raise ValueError(f"{key} = {values} cannot be a program input: it must be a nonzero number")
            _check_lane_path(path, resolved[0], "cannot be a program input")
        except ValueError:
            if strict:
                raise
            continue
        paths.append(path[1:])
        for row, v in zip(table, values):
            row.append(float(v))
    return paths, table


def with_values(cfg: dict, paths: list[tuple], values) -> dict:
    """``cfg`` with ``values[i]`` at ``paths[i]`` (nested dicts along the way are copied)."""
    out = dict(cfg)
    for path, value in zip(paths, values):
        node = out
        for part in path[:-1]:
            node[part] = dict(node[part])
            node = node[part]
        node[path[-1]] = value
    return out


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
