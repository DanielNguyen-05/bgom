"""YAML config loading with `_base_` inheritance and command-line overrides.

A config file may contain a top-level key ``_base_`` (a path, relative to the
file, or a list of paths). Base files are loaded first and the current file is
deep-merged on top. Command-line overrides use dotted keys, e.g.::

    --set model.gate=sigmoid train.lr=1e-4 loss.lambda_occ=0

Values are parsed with ``yaml.safe_load`` so ``1e-4``, ``true``, ``[1,2]`` work.
"""
from __future__ import annotations

import copy
import os
from typing import Any, Iterable

import yaml


class Config(dict):
    """A dict with attribute access (``cfg.model.d``). Nested dicts are converted."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for k, v in list(self.items()):
            self[k] = _wrap(v)

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(f"Config has no key '{name}'") from e

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = _wrap(value)

    def __deepcopy__(self, memo):
        return Config(copy.deepcopy(dict(self), memo))

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def to_dict(self) -> dict:
        return _unwrap(self)


def _wrap(v: Any) -> Any:
    if isinstance(v, Config):
        return v
    if isinstance(v, dict):
        return Config(v)
    if isinstance(v, list):
        return [_wrap(x) for x in v]
    return v


def _unwrap(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _unwrap(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_unwrap(x) for x in v]
    return v


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml_recursive(path: str, _seen: tuple[str, ...] = ()) -> dict:
    path = os.path.abspath(path)
    if path in _seen:
        raise ValueError(f"Circular _base_ include: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    bases = data.pop("_base_", None)
    if bases is None:
        return data
    if isinstance(bases, str):
        bases = [bases]
    merged: dict = {}
    for b in bases:
        bpath = b if os.path.isabs(b) else os.path.join(os.path.dirname(path), b)
        merged = deep_merge(merged, _load_yaml_recursive(bpath, _seen + (path,)))
    return deep_merge(merged, data)


def set_dotted(d: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = d
    for p in parts[:-1]:
        if p not in node or not isinstance(node[p], dict):
            node[p] = {}
        node = node[p]
    node[parts[-1]] = value


def parse_overrides(items: Iterable[str] | None) -> dict:
    out: dict = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got '{item}'")
        k, v = item.split("=", 1)
        set_dotted(out, k.strip(), yaml.safe_load(v))
    return out


def load_config(path: str | None = None, overrides: Iterable[str] | None = None,
                base: dict | None = None) -> Config:
    data: dict = copy.deepcopy(base) if base else {}
    if path:
        data = deep_merge(data, _load_yaml_recursive(path))
    data = deep_merge(data, parse_overrides(overrides))
    return Config(data)


def save_config(cfg: Config | dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    d = cfg.to_dict() if isinstance(cfg, Config) else cfg
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True)
