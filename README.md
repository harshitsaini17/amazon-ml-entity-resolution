# Business Entity Resolution — Phase A

For every Source 1 business, find all Source 2 / Source 3 records describing the
same real-world business. Scored by macro F0.5 per S1 entity (precision counts
double), singletons included.

Phase A scope: Stage 0 (ingest + profile), Stage 1 (normalize), Stage 2 (two-way
candidate search), Stage 2b (heuristic baseline), then the Phase A report.
Stages 3-4 (LightGBM, per-entity decision) are Phase B and are not built here.

Spec: `docs/PHASE_A_SPEC.md`. Plan: `docs/superpowers/plans/`.

## Reproduce

```bash
uv venv --python 3.11 && source .venv/bin/activate.fish
uv pip install -r requirements.txt
ln -sfn ../student_resource/dataset dataset   # raw TSVs, not committed

python -m src.run --stage 0 --split train --mode full
python -m src.run --verify 0 --mode full
# ... stages 1, 2, 2b for --split train and --split test
python -m src.run --report
```

Outputs land in `output/matching_results.tsv` and `output/candidate_pairs.tsv`.
Validate with:

```bash
python utils/validate_submission.py -m output/matching_results.tsv \
  -c output/candidate_pairs.tsv -t dataset/test
```
