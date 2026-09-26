#!/usr/bin/env bash
# Build <team>_submission.zip in the layout student_resource/README.md requires:
#
#   <team>_submission.zip
#   ├── output/{matching_results.tsv,candidate_pairs.tsv}
#   ├── code/business_entity_resolution/{src/,README.md,requirements.txt,...}
#   └── Documentation_template.md
#
#   scripts/make_submission.sh TEAM [--skip-validate]
#
# The official validator runs first and a failure aborts the build, so a zip that would
# be rejected is never produced. Code is copied from the working tree without data,
# artifacts, caches or the venv; configs/ and scripts/ go in because src/ needs them to
# reproduce the outputs.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-.venv/bin/python}"

team="${1:-}"
[[ -n "$team" && "$team" != -* ]] || { echo "usage: $0 TEAM [--skip-validate]" >&2; exit 2; }
[[ "$team" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "team name may use letters, digits, _ . - only" >&2; exit 2; }
skip_validate="${2:-}"

for f in output/matching_results.tsv output/candidate_pairs.tsv docs/Documentation.md; do
    [[ -f "$f" ]] || { echo "missing $f" >&2; exit 2; }
done

if [[ "$skip_validate" != "--skip-validate" ]]; then
    "$PY" utils/validate_submission.py -m output/matching_results.tsv \
        -c output/candidate_pairs.tsv -t dataset/test
fi

stage="$(mktemp -d)"
trap 'rm -r -- "$stage"' EXIT
code="$stage/code/business_entity_resolution"
mkdir -p "$stage/output" "$code"
# Hard links where possible: candidate_pairs.tsv is ~1 GB and a copy only feeds zip.
cp -l output/matching_results.tsv output/candidate_pairs.tsv "$stage/output/" 2>/dev/null \
    || cp output/matching_results.tsv output/candidate_pairs.tsv "$stage/output/"
tar -c --exclude='__pycache__' --exclude='*.py[cod]' --exclude='.pytest_cache' \
    src configs scripts utils docs README.md Makefile pyproject.toml \
    requirements.txt requirements.lock.txt | tar -x -C "$code"
cp docs/Documentation.md "$stage/Documentation_template.md"

out="$ROOT/${team}_submission.zip"
[[ -e "$out" ]] && { echo "$out exists; move it away first" >&2; exit 2; }
(cd "$stage" && zip -q -r "$out" output code Documentation_template.md)
echo "wrote $out"
unzip -l "$out" | tail -n 1
