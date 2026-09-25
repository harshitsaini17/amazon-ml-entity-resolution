"""Config loading. Every tunable lives in YAML; code holds no magic numbers."""
from __future__ import annotations

import hashlib
import types
from pathlib import Path
from typing import Any

import yaml

# Subtrees that change what candidate generation produces. G2.4 asserts that the train
# and test candidate files were built by the same code and config, so it compares only
# these: the intended workflow is to run Stage 2 on train, tune Stage 2b against it, then
# run Stage 2 on test. Hashing the whole tree would make an edit to `stage2b.grid`, a
# gate threshold or an output path fail G2.4 as if the candidates had changed, and the
# tempting response to a gate failing for a non-reason is to weaken the gate.
CANDIDATE_KEYS = ("seed", "ingest", "split", "stage1", "stage2")

# `dev` is deliberately excluded: dev mode subsamples, so a dev file and a full file can
# share a candidate hash. Stage 2 records `mode` in the Parquet metadata alongside the
# hash, and G2.4 checks both.
RESERVED = ("hash", "candidate_hash", "full_hash", "raw", "get")


class Config(types.SimpleNamespace):
    """Attribute-access view over the YAML tree, frozen after construction.

    Frozen because `candidate_hash` is computed once at load and is the value G2.4
    compares: a config mutated at run time would produce a hash that no longer describes
    the config that generated the data.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError(
                f"Config is frozen; cannot set {name!r}. Change configs/default.yaml "
                "and reload, so the config hash keeps describing the config in use."
            )
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"Config is frozen; cannot delete {name!r}")

    @staticmethod
    def wrap(value: Any) -> Any:
        if isinstance(value, dict):
            return Config(**{k: Config.wrap(v) for k, v in value.items()})
        if isinstance(value, list):
            return [Config.wrap(v) for v in value]
        return value

    def get(self, name: str, default: Any = None) -> Any:
        return getattr(self, name, default)

    @property
    def candidate_hash(self) -> str:
        """What G2.4 compares: covers only the subtrees that affect candidates."""
        return self._candidate_hash

    @property
    def full_hash(self) -> str:
        """Whole-tree hash, recorded for provenance. Never used as a gate value."""
        return self._full_hash

    @property
    def hash(self) -> str:
        """Alias for `candidate_hash`, the hash that gates and Parquet metadata use."""
        return self._candidate_hash

    @property
    def raw(self) -> dict:
        return self._raw


def _digest(tree: Any) -> str:
    """Hash the canonical YAML dump, not the file text, so comments and key order never
    change the hash. Stable within a pinned PyYAML, which is what G2.4 relies on: it
    compares two runs made in the same environment."""
    canonical = yaml.safe_dump(tree, sort_keys=True, default_flow_style=False)
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def load_config(path: str | Path = "configs/default.yaml") -> Config:
    src = Path(path)
    tree = yaml.safe_load(src.read_text())
    if not isinstance(tree, dict):
        raise ValueError(f"{src} does not contain a YAML mapping (it parsed as {type(tree).__name__})")

    collisions = sorted(set(tree) & set(RESERVED))
    if collisions:
        raise ValueError(
            f"{src} uses reserved top-level key(s) {collisions}; rename them so they "
            "cannot shadow the config's own accessors"
        )
    missing = [k for k in CANDIDATE_KEYS if k not in tree]
    if missing:
        raise ValueError(f"{src} is missing required section(s) {missing}")

    cfg = Config.wrap(tree)
    object.__setattr__(cfg, "_candidate_hash", _digest({k: tree[k] for k in CANDIDATE_KEYS}))
    object.__setattr__(cfg, "_full_hash", _digest(tree))
    object.__setattr__(cfg, "_raw", tree)
    return cfg
