"""Single CLI entry point. Stages are idempotent and read the previous stage's Parquet.

    python -m src.run --stage 0|1|2|2m|2b|3 --split train|test --mode dev|full
    python -m src.run --verify 0|1|2|2b --mode dev|full
    python -m src.run --report

A failed gate exits non-zero so a shell chain stops rather than running the next stage
on unverified data.
"""
from __future__ import annotations

import argparse
import importlib
import sys

from src.config import load_config
from src.io_utils import available_ram_gb, machine_spec, step, write_json

# Stage id -> module implementing run(cfg, split, mode) -> dict
STAGE_MODULES = {
    "0": "src.stage0_ingest",
    "1": "src.stage1_normalize",
    "2": "src.stage2_search",
    # The merge is its own stage rather than a tail call from the search. The search is
    # the expensive half -- hours per split -- and its parts are on disk, so a merge that
    # has to be re-run (a changed cap, a fixed bug) must not drag the search with it.
    "2m": "src.stage2_merge",
    "2b": "src.stage2b_baseline",
    # Pair classifier + tuned decision; replaces 2b's submission when run after it.
    "3": "src.stage3_model",
}
# Only stages that own gates get a verifier. 2m has none of its own: it writes
# candidates.parquet, which stage 2's gates (G2.1-G2.5) judge.
VERIFY_MODULES = {s: f"src.verify.verify_stage{s}" for s in ("0", "1", "2", "2b")}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="src.run", description="Business Entity Resolution, Phase A"
    )
    p.add_argument("--stage", choices=sorted(STAGE_MODULES), help="run a stage")
    p.add_argument("--verify", choices=sorted(VERIFY_MODULES), help="verify a stage's gates")
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--mode", choices=["dev", "full"], default="dev")
    p.add_argument("--report", action="store_true", help="assemble the Phase A report")
    p.add_argument("--config", default="configs/default.yaml")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not (args.stage or args.verify or args.report):
        parser.error("one of --stage, --verify or --report is required")

    cfg = load_config(args.config)
    spec = machine_spec()
    print(
        f"machine: {spec['cores']} cores, {spec['ram_total_gb']} GB RAM "
        f"({available_ram_gb()} GB available) | config hash: {cfg.hash}",
        file=sys.stderr,
    )

    if args.report:
        importlib.import_module("src.report").assemble(cfg)
        return 0

    if args.stage:
        module = importlib.import_module(STAGE_MODULES[args.stage])
        with step(f"stage{args.stage} run split={args.split} mode={args.mode}"):
            metrics = module.run(cfg, args.split, args.mode)
        write_json(metrics, f"reports/stage{args.stage}_run_{args.split}_{args.mode}.json")
        return 0

    module = importlib.import_module(VERIFY_MODULES[args.verify])
    with step(f"verify{args.verify} mode={args.mode}"):
        metrics, ok = module.verify(cfg, args.mode)
    write_json(metrics, f"reports/stage{args.verify}_metrics_{args.mode}.json")
    if not ok:
        print(
            f"GATE FAILURE in stage {args.verify}: see reports/"
            f"stage{args.verify}_gates_{args.mode}.md and reports/BLOCKERS.md",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
