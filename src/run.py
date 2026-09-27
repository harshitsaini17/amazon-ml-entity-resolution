"""Single CLI entry point. Stages are idempotent and read the previous stage's Parquet.

    python -m src.run --stage 0|1|2|2m|2b|3 --split train|test --mode dev|full
    python -m src.run --verify 0|1|2|2b --mode dev|full
    python -m src.run --stage 2 --split test --mode full --resume --countries us
    python -m src.run --evaluate [--layers L1,L4]     # per-layer evaluation + debug rows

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
    p.add_argument("--evaluate", action="store_true",
                   help="evaluate every pipeline layer; writes reports/layers/")
    p.add_argument("--layers", default=None,
                   help="--evaluate only: comma-separated subset of L0,L1,L2,L2m,L3,L4,L5")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="KEY=VALUE",
                   help="override a config value, e.g. --set stage2.query_cap_per_country=25000")
    # Stage 2 only: the search is the multi-hour stage, so it is the one worth resuming
    # and the one worth splitting across machines by country.
    p.add_argument("--resume", action="store_true",
                   help="stage 2: skip countries whose search parts are complete")
    p.add_argument("--countries", default=None,
                   help="stage 2: comma-separated normalized countries to search (e.g. us,india)")
    p.add_argument("--shard", default=None, metavar="I/N",
                   help="stage 2: run only slice I of N (0-based) of the S1 queries, for "
                        "forward retrievers; join slices with --combine-shards")
    p.add_argument("--combine-shards", action="store_true",
                   help="stage 2: join complete shard sets into part.parquet, then exit")
    p.add_argument("--retrievers", default=None,
                   help="stage 2: comma-separated retrievers to run (e.g. R2 or R1,R4); "
                        "splits one country across machines")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if sum(map(bool, (args.stage, args.verify, args.evaluate))) != 1:
        parser.error("exactly one of --stage, --verify or --evaluate is required")
    if args.layers and not args.evaluate:
        parser.error("--layers applies to --evaluate only")

    if ((args.resume or args.countries or args.retrievers or args.shard
         or args.combine_shards) and args.stage != "2"):
        parser.error("--resume, --countries, --retrievers, --shard and --combine-shards "
                     "apply to --stage 2 only")
    shard = None
    if args.shard:
        try:
            i, n = (int(x) for x in args.shard.split("/"))
        except ValueError:
            parser.error("--shard takes I/N, e.g. --shard 0/3")
        shard = (i, n)

    cfg = load_config(args.config, args.overrides)
    spec = machine_spec()
    print(
        f"machine: {spec['cores']} cores, {spec['ram_total_gb']} GB RAM "
        f"({available_ram_gb()} GB available) | config hash: {cfg.hash}",
        file=sys.stderr,
    )

    if args.evaluate:
        from src.evaluate_layers import evaluate
        layers = [x.strip() for x in args.layers.split(",") if x.strip()] if args.layers else None
        try:
            metrics = evaluate(cfg, layers)
        except ValueError as exc:
            parser.error(str(exc))
        return 1 if metrics["n_fail"] else 0

    if args.combine_shards:
        from src.stage2_search import combine_shards
        for key, status in combine_shards(cfg, args.split).items():
            print(f"[stage2] {key}: {status}", flush=True)
        return 0

    if args.stage:
        module = importlib.import_module(STAGE_MODULES[args.stage])
        with step(f"stage{args.stage} run split={args.split} mode={args.mode}"):
            extra = {}
            if args.stage == "2":
                extra = {"resume": args.resume,
                         "countries": ([c.strip() for c in args.countries.split(",") if c.strip()]
                                       if args.countries else None),
                         "retrievers": ([r.strip().upper() for r in args.retrievers.split(",")
                                         if r.strip()] if args.retrievers else None),
                         "shard": shard}
            metrics = module.run(cfg, args.split, args.mode, **extra)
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
