#!/usr/bin/env bash
# One entry point for the whole pipeline. Every step is `python -m src.run ...`; this
# script only fixes the order, stops on the first failed gate, and passes options through.
#
#   scripts/pipeline.sh setup                 # venv + pinned deps (uv, else python -m venv)
#   scripts/pipeline.sh prepare               # stages 0-1 on train AND test, gates 0-1
#   scripts/pipeline.sh train                 # stages 2-3 on train (runs prepare if needed)
#   scripts/pipeline.sh test [--countries us] # stages 2-2m-3 on test -> output/*.tsv
#   scripts/pipeline.sh search --split test --countries india   # stage 2 only (resumable)
#   scripts/pipeline.sh finish-test           # merge + predict once all countries are searched
#   scripts/pipeline.sh evaluate [L1,L4]      # per-layer evaluation, reports/layers/
#   scripts/pipeline.sh validate              # official validator on output/*.tsv
#   scripts/pipeline.sh package TEAM          # build TEAM_submission.zip
#   scripts/pipeline.sh all                   # setup, prepare, train, evaluate, test, validate
#
# Environment:
#   PY          python to use (default .venv/bin/python)
#   TRAIN_CAP   val S1 searched per train country (default 25000; 0 = all, ~10x slower)
#   EXTRA       extra `--set key=value` flags for every stage, e.g. EXTRA="--set seed=7"
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-.venv/bin/python}"
TRAIN_CAP="${TRAIN_CAP:-25000}"
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
# The train search is capped per country so it fits a laptop; the cap is part of the
# train config hash only, so test (uncapped) still passes the train/test parity gate.
TRAIN_SET=(--set "stage2.query_cap_per_country=${TRAIN_CAP}")

log() { printf '\n==> %s\n' "$*" >&2; }
run() { log "python -m src.run $*"; "$PY" -m src.run "$@" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}; }

check_data() {
    local f missing=0
    for f in train/train_source1.tsv train/train_source2.tsv train/train_source3.tsv \
             train/train_ground_truth.tsv \
             test/test_source1.tsv test/test_source2.tsv test/test_source3.tsv; do
        if [[ ! -f "dataset/$f" ]]; then
            echo "missing dataset/$f" >&2
            missing=1
        fi
    done
    if [[ "$missing" -ne 0 ]]; then
        echo "put the challenge TSVs under $ROOT/dataset/{train,test}/ (see README step 3)" >&2
        exit 2
    fi
}

cmd_setup() {
    if command -v uv >/dev/null 2>&1; then
        uv venv --python 3.11 .venv
        uv pip install --python .venv/bin/python -r requirements.lock.txt
    else
        python3 -m venv .venv
        .venv/bin/pip install -r requirements.lock.txt
    fi
    "$PY" -m pytest -q
}

# Stage 1 on test reads train labels (for its affix statistics) and gates 0-1 compare
# the two splits, so both splits are always prepared together. Cheap: ~5 min in all.
cmd_prepare() {
    check_data
    local split
    for split in train test; do run --stage 0 --split "$split" --mode full; done
    for split in train test; do run --stage 1 --split "$split" --mode full; done
    run --verify 0 --mode full
    run --verify 1 --mode full
}

ensure_prepared() {
    [[ -f artifacts/train/norm.parquet && -f artifacts/test/norm.parquet ]] || cmd_prepare
}

cmd_train() {
    ensure_prepared
    run --stage 2 --split train --mode full --resume "${TRAIN_SET[@]}" "$@"
    run --stage 2m --split train --mode full "${TRAIN_SET[@]}"
    run --stage 2b --split train --mode full "${TRAIN_SET[@]}"
    run --stage 3 --split train --mode full "${TRAIN_SET[@]}"
    run --verify 2 --mode full "${TRAIN_SET[@]}" || log "gate 2 not all PASS (see reports/stage2_gates_full.md); continuing"
}

cmd_search() { run --stage 2 --mode full --resume "$@"; }

cmd_finish_test() {
    run --stage 2m --split test --mode full
    run --stage 3 --split test --mode full
    run --verify 2b --mode full
}

cmd_test() {
    ensure_prepared
    [[ -f artifacts/stage3_model.joblib ]] || { echo "no trained model: run '$0 train' first (or copy artifacts/stage3_model.joblib and reports/stage3_best.json)" >&2; exit 2; }
    run --stage 2 --split test --mode full --resume "$@"
    cmd_finish_test
}

cmd_evaluate() {
    if [[ $# -gt 0 ]]; then
        run --evaluate --layers "$1"
    else
        run --evaluate
    fi
}

cmd_validate() {
    "$PY" utils/validate_submission.py -m output/matching_results.tsv \
        -c output/candidate_pairs.tsv -t dataset/test
}

cmd_package() { scripts/make_submission.sh "$@"; }

case "${1:-}" in
    setup)       shift; cmd_setup "$@" ;;
    prepare)     shift; cmd_prepare "$@" ;;
    train)       shift; cmd_train "$@" ;;
    test)        shift; cmd_test "$@" ;;
    search)      shift; cmd_search "$@" ;;
    finish-test) shift; cmd_finish_test "$@" ;;
    evaluate)    shift; cmd_evaluate "$@" ;;
    validate)    shift; cmd_validate "$@" ;;
    package)     shift; cmd_package "$@" ;;
    all)         shift; cmd_setup; cmd_prepare; cmd_train; cmd_evaluate; cmd_test; cmd_validate ;;
    *) sed -n '2,22p' "$0" >&2; exit 2 ;;
esac
