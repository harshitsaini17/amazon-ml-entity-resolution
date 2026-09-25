"""Config loading. Every tunable lives in YAML; code holds no magic numbers."""
from __future__ import annotations

import hashlib
import types
from pathlib import Path
from typing import Any

import yaml


class Config(types.SimpleNamespace):
    """Attribute-access view over the YAML tree."""

    @staticmethod
    def wrap(value: Any) -> Any:
        if isinstance(value, dict):
            return Config(**{k: Config.wrap(v) for k, v in value.items()})
        if isinstance(value, list):
            return [Config.wrap(v) for v in value]
        return value

    def get(self, name: str, default: Any = None) -> Any:
        return getattr(self, name, default)


def load_config(path: str | Path = "configs/default.yaml") -> Config:
    tree = yaml.safe_load(Path(path).read_text())
    cfg = Config.wrap(tree)
    # Hash the canonical dump, not the file text, so comments never change the hash (G2.4).
    canonical = yaml.safe_dump(tree, sort_keys=True, default_flow_style=False)
    cfg.hash = hashlib.sha256(canonical.encode()).hexdigest()[:12]
    cfg.raw = tree
    return cfg
