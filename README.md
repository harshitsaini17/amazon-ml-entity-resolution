# Business Entity Resolution

For every Source 1 (S1) business, find every Source 2 / Source 3 record that describes the
same real-world business. Scoring is macro F0.5 per S1 entity (precision counts double),
with singletons included.

```
TSV ─► S0 ingest ─► S1 normalize ─► S2 search (per country) ─► S2m merge ─► S3 classify + decide ─► output/*.tsv
        raw_s*.parquet   norm.parquet     R1 name / R2 addr / R4 reverse   candidates    GBM + tuned rule
```

## Status (2026-09-26)

| | value |
| --- | --- |
| Validation macro F0.5 (India val, out of sample) | **0.9117**. Oracle over the same candidates: 0.9687 |
| Retrieval recall / pair classifier AUC | 0.9199 / 0.9994 |
| Test search complete | **France only**. India has R1 only; US has not been searched |
| Current `output/matching_results.tsv` | Valid. France rows are filled; India and US rows are empty |

Empty rows are valid but score zero for any S1 that has matches. The biggest remaining
gain is finishing the test search for India and US. See
[Running on several machines](#running-on-several-machines). The model was trained on
India val only, because the train search for US was never run.

## Quick start

```bash
git clone git@github.com:harshitsaini17/business-entity-resolution.git
cd business-entity-resolution
ln -sfn /path/to/student_resource/dataset dataset   # dataset/{train,test}/*.tsv, not committed
scripts/pipeline.sh setup      # .venv on Python 3.11, pinned deps, unit tests
scripts/pipeline.sh all        # prepare, train, test, evaluate, validate
```

Requirements: Python 3.11, [uv](https://docs.astral.sh/uv/) (optional; falls back to
`python3 -m venv`), and about 12 GB of RAM. Every step is also a Make target:
`make setup prepare train test evaluate validate package TEAM=name`, and `make tests`
for the unit tests.

## Pipeline steps

`scripts/pipeline.sh` fixes the order and stops at the first failed gate. Each step
calls `python -m src.run`, so any step can also be run on its own.

| command | runs | time (12 cores) |
| --- | --- | --- |
| `pipeline.sh prepare` | stages 0 and 1 on train and test, gates 0 and 1 | ~6 min |
| `pipeline.sh train` | stage 2 search (capped at `TRAIN_CAP`=25000 val S1 per country), 2m merge, 2b rule baseline, 3 classifier; gate 2 | search ~1-2 h per country, rest ~6 min |
| `pipeline.sh test` | stage 2 search on all test S1, 2m, 3; gate 2b | France 79 min measured; India and US roughly 8-14 h each (extrapolated) |
| `pipeline.sh evaluate [L1,L4]` | per-layer evaluation | ~1 min |
| `pipeline.sh validate` | official validator on `output/*.tsv` | ~1 min |
| `pipeline.sh package TEAM` | validator, then `TEAM_submission.zip` | ~1 min |

Stage 2 is the only slow stage. It always runs with `--resume`: a country whose search
parts already exist under the current config is skipped, so an interrupted run carries
on from where it stopped.

Config: every tunable lives in `configs/default.yaml`. You can override one without
editing the file:

```bash
python -m src.run --stage 3 --split train --mode full --set stage2.query_cap_per_country=25000
EXTRA="--set evaluate.n_debug_rows=1000" scripts/pipeline.sh evaluate
```

Every artifact records the hash of the config it was built under. A stage refuses
inputs built under a different config, so a stale file can't leak into a result.
`search_hash` ignores only the train query cap. That is how a capped train search and
an uncapped test search still pass the train/test parity gate G2.4.

### Stages

| stage | module | what it does |
| --- | --- | --- |
| 0 | `src/stage0_ingest.py` | Converts TSV to Parquet (`raw_s{1,2,3}`, `gt_links`, `gt_entities`) and makes a 10% md5 val split of train S1 |
| 1 | `src/stage1_normalize.py` | Normalizes country, name (core / legal form / numerals) and address (postcode, house number, digit groups, quality tier); computes name frequency |
| 2 | `src/stage2_search.py` | For each country: R1 word TF-IDF on name, R2 on address, R4 reverse pool-to-S1 search. Sparse top-k cosine |
| 2m | `src/stage2_merge.py` | Union of retrievers, ranked and capped at 100 per S1. Writes `candidates.parquet` and `output/candidate_pairs.tsv` |
| 2b | `src/stage2b_baseline.py` | Rule baseline over cosine scores, tuned on val. Superseded by stage 3 |
| 3 | `src/stage3_model.py` | 35 pair features into HistGradientBoosting. Fits on val half A, tunes the decision rule on half B for F0.5, refits on all val. Writes `output/matching_results.tsv` |

## Evaluation and debugging, layer by layer

`python -m src.run --evaluate` (or `pipeline.sh evaluate`) checks each layer against the
invariant that layer has to hold. That way a low final score can be traced to the layer
that caused it. It writes `reports/layers/layer_gates.md` (PASS/WARN/FAIL per check),
`reports/layers/layer_metrics.json`, and TSVs of failing examples with raw text of both
sides in `reports/layers/debug/`. It exits non-zero if any check FAILs.

| layer | invariant checked | debug output |
| --- | --- | --- |
| L0 ingest | Row counts match the dataset; ids are unique and correctly prefixed; every labeled match id exists in S2/S3 | none |
| L1 normalize | **Country block:** both records of every true pair land in the same normalized country. A pair split across countries can never be found, because every search runs inside one country. Also checked: no S1 in a country with an empty pool, and the empty-name share | `L1_country_split_pairs.tsv` |
| L2 retrieval | Recall of true pairs for each retriever alone and for their union, per country, over the val S1 that were searched | none |
| L2m merge | Recall lost to the 100-per-S1 cap, recall@k, candidates per S1, reduction ratio, and the **oracle F0.5** (the best any decision could score on these candidates) | `L2m_retrieval_misses.tsv` |
| L3 model | Out-of-sample ROC AUC and average precision; calibration by score decile | none |
| L4 decision | Out-of-sample macro F0.5 against the all-empty baseline and the oracle. Every error is labelled as a wrong merge, a decision miss (scored but rejected) or a retrieval miss | `L4_false_positives.tsv`, `L4_decision_misses.tsv` |
| L5 submission | Test files: every S1 exactly once, only S2/S3 ids, no duplicates, matches a subset of candidates, and each country's search is complete with at least 90% of its S1 having candidates | none |

L2 to L4 are measured on the same population: the val S1 that stage 2 searched. Their
numbers chain together. For example, L2m oracle minus L4 F0.5 is exactly what the
decision layer loses. L3 and L4 read `artifacts/train/stage3_val_scores.parquet`,
which holds out-of-sample scores written by `--stage 3 --split train`. Nothing is
re-scored on data the model was fitted on.

Current results (full table in `reports/layers/layer_gates.md`):

```
L1 country block        100.0000% of 7,638,365 true pairs in one country   PASS
L2 union recall         0.9199 (R1 0.397, R2 0.861)                        FAIL (gate 0.95)
L2m cap loss            0.0000;  oracle F0.5 0.9687                         PASS
L3 AUC                  0.9994  (AP 0.9873)                                 PASS
L4 macro F0.5           0.9117  (P 0.970, R 0.838; all-empty 0.054)         PASS
L4 errors               1,126 wrong merges, 3,587 decision misses, 3,460 retrieval misses
L5 coverage             france complete; india, us not searched            WARN
```

The stage gates (`python -m src.run --verify 0|1|2|2b --mode full`) are separate from
the layer evaluation. They check each stage's own contract and write
`reports/stage*_gates_full.md`.

## Running on several machines

Stage 2 search on test is the multi-hour step, and each country is independent. You
can split the countries across laptops and copy the results back:

```bash
# on every machine: clone, link the dataset, set up, and prepare (normalizing is deterministic)
scripts/pipeline.sh setup && scripts/pipeline.sh prepare

# machine A                                     # machine B
scripts/pipeline.sh search --split test \       scripts/pipeline.sh search --split test \
    --countries india                               --countries us

# copy B's parts to the main machine (parts are per retriever, per country)
rsync -a B:business-entity-resolution/artifacts/test/search/ artifacts/test/search/

# on the main machine, which holds the trained model
scripts/pipeline.sh finish-test    # merge + predict + gate 2b
scripts/pipeline.sh evaluate L5    # confirms every country is searched
```

Each part is `artifacts/{split}/search/R{1,2,4}/country=<c>/part.parquet`, and it
records the config hash it was built under. That gives you three guarantees:

- A part built on another machine is accepted only if that machine used the same
  config.
- A half-finished country (for example India, which currently has R1 only) keeps its
  finished retrievers and redoes only the missing ones.
- The merge refuses parts from a different config, so a mismatched machine can't
  corrupt the result.

Training can be split the same way: run `pipeline.sh search --split train --countries
us --set stage2.query_cap_per_country=25000`, then copy `artifacts/train/search/`. Then
retrain with `pipeline.sh train`, which skips the countries that are already done.

Moving a trained model to another machine requires `artifacts/stage3_model.joblib` and
`reports/stage3_best.json`. `artifacts/` is not committed.

## Producing the submission

1. Make sure every test country is searched: `scripts/pipeline.sh evaluate L5` should
   show no WARN rows. Then run `scripts/pipeline.sh finish-test`.
2. Validate: `scripts/pipeline.sh validate`. This runs the official
   `utils/validate_submission.py`; exit code 0 means the files are safe to submit.
3. Upload `output/matching_results.tsv` to the leaderboard.
4. Fill in the team fields in `docs/Documentation.md`.
5. Build the final package: `scripts/pipeline.sh package TEAM`. It runs the validator
   again, then writes `TEAM_submission.zip` in the layout the challenge requires:

```
TEAM_submission.zip
├── output/{matching_results.tsv, candidate_pairs.tsv}
├── code/business_entity_resolution/{src/, configs/, scripts/, utils/, docs/, README.md, requirements.txt, ...}
└── Documentation_template.md      # the filled-in docs/Documentation.md
```

## Repository layout

```
configs/default.yaml     every tunable, with the measurements behind each choice
src/run.py               CLI: --stage, --verify, --evaluate, --set, --resume, --countries
src/stage*.py            pipeline stages (table above)
src/evaluate_layers.py   per-layer evaluation
src/verify/              stage gates
src/tests/               unit tests (make tests)
scripts/pipeline.sh      end-to-end driver;  scripts/make_submission.sh  zip builder
scripts/probe_*.py       one-off calibration probes behind reports/calib/
utils/validate_submission.py   official validator (unchanged)
reports/                 gates, metrics, run log (timing and memory per step), design notes
docs/                    methodology write-up (Documentation.md), Phase A spec, plans
```

Not committed, and regenerated by the pipeline: `dataset/`, `artifacts/` (Parquet,
several GB) and `output/` (`candidate_pairs.tsv` is about 1 GB).
