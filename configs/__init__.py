"""Configuration loading.

All experiment parameters live in YAML files next to this module, so the same code
path is used by the single-run CLI, the unit tests and the benchmark.
"""
from __future__ import annotations

import copy
import functools
import pathlib

import yaml

CONFIG_DIR = pathlib.Path(__file__).resolve().parent

_FILES = {
    "robot": "robot.yaml",
    "map": "map.yaml",
    "mpc": "mpc.yaml",
    "perception": "perception.yaml",
    "risk": "risk.yaml",
    "methods": "methods.yaml",
}


def load_file(name: str) -> dict:
    """Load one raw YAML config by key (``robot``, ``map``, ...)."""
    path = CONFIG_DIR / _FILES[name]
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@functools.lru_cache(maxsize=1)
def load_all() -> dict:
    """Load every config once (cached). Callers must not mutate the result."""
    return {key: load_file(key) for key in _FILES}


def configs(overrides: dict | None = None) -> dict:
    """Deep copy of the full config tree, optionally with dotted-path overrides.

    >>> cfg = configs({"mpc": {"N": 30}})   # cfg["mpc"]["N"] == 30
    """
    cfg = copy.deepcopy(load_all())
    for section, values in (overrides or {}).items():
        if section not in cfg:
            cfg[section] = {}
        cfg[section].update(values)
    return cfg
