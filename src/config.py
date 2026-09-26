"""Config loading. Every tunable lives in YAML; code holds no magic numbers."""
from __future__ import annotations

import copy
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
RESERVED = ("hash", "candidate_hash", "full_hash", "search_hash", "raw", "get")

# Keys that change WHICH entities are searched but never what a searched entity
# retrieves. The query cap trades coverage for wall-clock: train is usually searched
# capped and test uncapped, and G2.4 should still see "same candidate generation".
QUERY_SELECTION_KEYS = (("stage2", "query_cap_per_country"),)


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
            node = Config(**{k: Config.wrap(v) for k, v in value.items()})
            # Every node keeps its own mapping, not just the root. `raw` reads `_raw`, so
            # without this it raised AttributeError on any nested section, and the word
            # lists in `stage1` are needed as plain dicts (Polars takes a dict, not an
            # attribute namespace).
            object.__setattr__(node, "_raw", value)
            return node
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
    def search_hash(self) -> str:
        """`candidate_hash` minus the query-selection keys; what G2.4 compares when the
        candidate files carry it."""
        return self._search_hash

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
        """This node's plain mapping, at any depth."""
        return self._raw


def _check_reserved(tree: dict, path: tuple[str, ...] = ()) -> None:
    """Reject a reserved key at any depth, not just the top level.

    `raw` and `get` are accessors on every node, so a nested section containing either
    would be shadowed: the config would load, and reading it would silently return the
    accessor instead of the configured value.
    """
    for key, value in tree.items():
        if key in RESERVED:
            where = ".".join(path + (str(key),))
            raise ValueError(
                f"reserved key {where!r}; rename it so it cannot shadow the config's "
                "own accessors"
            )
        if isinstance(value, dict):
            _check_reserved(value, path + (str(key),))


def _digest(tree: Any) -> str:
    """Hash the canonical YAML dump, not the file text, so comments and key order never
    change the hash. Stable within a pinned PyYAML, which is what G2.4 relies on: it
    compares two runs made in the same environment."""
    canonical = yaml.safe_dump(tree, sort_keys=True, default_flow_style=False)
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def apply_overrides(tree: dict, overrides: list[str]) -> dict:
    """Apply `dotted.key=value` overrides in place; values are parsed as YAML.

    Only existing keys may be overridden: a typo such as `stage2.querry_cap=1` would
    otherwise add a key nothing reads and the run would silently use the default.
    """
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ValueError(f"override {item!r} must look like section.key=value")
        *parents, leaf = key.split(".")
        node = tree
        for part in parents:
            if not isinstance(node.get(part), dict):
                raise ValueError(f"override {item!r}: {part!r} is not a config section")
            node = node[part]
        if leaf not in node:
            raise ValueError(f"override {item!r}: unknown key {key!r}")
        node[leaf] = yaml.safe_load(raw)
    return tree


def load_config(path: str | Path = "configs/default.yaml",
                overrides: list[str] | None = None) -> Config:
    src = Path(path)
    tree = yaml.safe_load(src.read_text())
    if not isinstance(tree, dict):
        raise ValueError(f"{src} does not contain a YAML mapping (it parsed as {type(tree).__name__})")
    if overrides:
        apply_overrides(tree, overrides)

    _check_reserved(tree)
    missing = [k for k in CANDIDATE_KEYS if k not in tree]
    if missing:
        raise ValueError(f"{src} is missing required section(s) {missing}")

    cfg = Config.wrap(tree)
    object.__setattr__(cfg, "_candidate_hash", _digest({k: tree[k] for k in CANDIDATE_KEYS}))
    object.__setattr__(cfg, "_full_hash", _digest(tree))
    search_tree = copy.deepcopy({k: tree[k] for k in CANDIDATE_KEYS})
    for section, key in QUERY_SELECTION_KEYS:
        search_tree.get(section, {}).pop(key, None)
    object.__setattr__(cfg, "_search_hash", _digest(search_tree))
    return cfg  # `_raw` is set by `Config.wrap`, for this node and every nested one.
