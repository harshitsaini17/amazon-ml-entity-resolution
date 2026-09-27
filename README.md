# Business Entity Resolution

For every business in Source 1, this project finds the records in Source 2 and
Source 3 that describe the same business. It then writes the two files the
challenge asks for:

- `output/matching_results.tsv`: the final matches, which is the file that gets scored.
- `output/candidate_pairs.tsv`: every candidate pair that was considered.

This README walks you through running the whole project on a fresh machine, from
start to finish. Follow the steps in order.

---

## Before you start

You need:

| what | why |
| --- | --- |
| Linux or macOS, with a terminal | the scripts are bash |
| **16 GB RAM** (12 GB free) | the biggest step peaks at about 11 GB |
| **30 GB free disk** | about 3 GB of input data, plus intermediate files |
| Python **3.11** | the pinned packages are built for 3.11 |
| `git`, `zip`, `unzip` | to fetch the code and build the submission |
| [uv](https://docs.astral.sh/uv/) (recommended) | installs Python 3.11 and the packages for you |

Install uv if you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## Step 1: Get the code

```bash
git clone https://github.com/harshitsaini17/business-entity-resolution.git
cd business-entity-resolution
```

Run every command from the rest of this guide **inside this folder**.

## Step 2: Install

```bash
scripts/pipeline.sh setup
```

This creates a `.venv/` folder with Python 3.11 and the exact package versions from
`requirements.lock.txt`, then runs the unit tests. It is working when the last line
says `270 passed`.

## Step 3: Add the dataset

The dataset is not in the repository because it is about 3 GB. Unzip the
challenge's `student_resource.zip` anywhere you like, then link its `dataset`
folder into this project:

```bash
ln -s /full/path/to/student_resource/dataset dataset
```

(Copying the folder here as `dataset/` also works.) Afterwards it must look exactly
like this. All 7 files are required:

```
dataset/
├── train/
│   ├── train_source1.tsv
│   ├── train_source2.tsv
│   ├── train_source3.tsv
│   └── train_ground_truth.tsv
└── test/
    ├── test_source1.tsv
    ├── test_source2.tsv
    └── test_source3.tsv
```

If a file is missing, the next step stops and tells you which one.

## Step 4: Prepare the data (about 6 minutes)

```bash
scripts/pipeline.sh prepare
```

This reads the TSV files and cleans the names, addresses and countries for both the
train and test data. At the end it runs two groups of checks, called gates. Every
line should say `PASS` (a `WARN` is fine).

## Step 5: Train (several hours)

```bash
scripts/pipeline.sh train
```

This step does three things:

1. **Searches for candidates.** For a sample of training businesses (25,000 per
   country), it finds up to 100 possible matches each. This part is slow: about 1 to
   2 hours per country.
2. **Trains the model.** A classifier learns to tell true matches from false ones.
   This takes about 5 minutes.
3. **Tunes the decision rule.** It picks the score thresholds that give the best F0.5
   on data the model has not seen.

When it finishes, the trained model is saved to `artifacts/stage3_model.joblib`
and `reports/stage3_best.json`. The validation score is printed in
`reports/stage3_model.md`.

> **If it gets interrupted**, run the same command again. Countries that are
> already finished are skipped, so it continues where it stopped.
>
> Want it faster, as a quick trial? Search fewer businesses:
> `TRAIN_CAP=5000 scripts/pipeline.sh train`. The score will be a little less reliable.

## Step 6: Evaluate (about 1 minute)

```bash
scripts/pipeline.sh evaluate
```

This checks every part of the pipeline separately, so you can see *where* matches
are lost, not just the final score. The results are written to
`reports/layers/layer_gates.md`.

| layer | question it answers | good result |
| --- | --- | --- |
| L0 data | Were all rows read, and are all IDs unique and valid? | PASS |
| L1 country filter | We only compare businesses **within the same country**. Did any true match end up with its two records in different countries? Such a pair could never be found. | 100% of true pairs in the same country |
| L2 search | What share of true matches did the search find? | above 0.95 |
| L2m merge | How many true matches did we lose by keeping only the top 100 candidates? | about 0 |
| L3 model | Does the model score true matches higher than false ones? (AUC) | above 0.95 |
| L4 decision | The final validation F0.5, and a breakdown of every mistake by cause | as high as possible |
| L5 submission | Are the test output files valid, and was every country searched? | PASS |

To see actual examples of mistakes, look in `reports/layers/debug/` after running
this step. Each file is a table with both records' real names and addresses (these
files are not committed, because they contain challenge data):

- `L1_country_split_pairs.tsv`: true matches split across two countries.
- `L2m_retrieval_misses.tsv`: true matches the search never found.
- `L4_false_positives.tsv`: wrong matches the model made.
- `L4_decision_misses.tsv`: true matches the model saw but rejected.

To rerun only some layers, name them: `scripts/pipeline.sh evaluate L1,L4`.

## Step 7: Run on the test data (the longest step)

```bash
scripts/pipeline.sh test
```

This searches candidates for **every** test business in every country (France,
India, US), then applies the trained model. It writes:

```
output/matching_results.tsv
output/candidate_pairs.tsv
```

France took 79 minutes on a 12-core laptop. India and US are larger and can take many
hours each. Like training, it resumes if you run it again after an interruption.
To split the work across several computers, see
[Using more than one computer](#using-more-than-one-computer).

## Step 8: Check the output files

```bash
scripts/pipeline.sh validate
```

This runs the challenge's official validator. It must end with
`PASS — no blocking issues found. Safe to submit.`

Also run `scripts/pipeline.sh evaluate L5`. Every country should show
`complete=True`. If a country shows `complete=False`, its businesses have empty
rows and score zero, so go back to Step 7.

## Step 9: Submit

1. **Leaderboard:** upload `output/matching_results.tsv`.
2. **Final zip:** open `docs/Documentation.md`, fill in the team name, members and
   date at the top, then run:

   ```bash
   scripts/pipeline.sh package YOUR_TEAM_NAME
   ```

   This runs the validator again and creates `YOUR_TEAM_NAME_submission.zip` in the
   layout the challenge requires:

   ```
   YOUR_TEAM_NAME_submission.zip
   ├── output/matching_results.tsv
   ├── output/candidate_pairs.tsv
   ├── code/business_entity_resolution/   (source code, README, requirements)
   └── Documentation_template.md          (your filled-in docs/Documentation.md)
   ```

**Short version, if everything goes well:**

```bash
scripts/pipeline.sh setup
ln -s /full/path/to/student_resource/dataset dataset
scripts/pipeline.sh all                    # prepare + train + evaluate + test + validate
scripts/pipeline.sh package YOUR_TEAM_NAME
```

---

## Using more than one computer

Searching test candidates is the slow part, and each country can be searched on its
own. So you can give each computer a different country:

1. **On every computer:** do Steps 1 to 4 (code, install, dataset, prepare).
2. **Each computer searches its own country.** Country names are lower case:
   `france`, `india`, `us`.

   ```bash
   # computer A
   scripts/pipeline.sh search --split test --countries india
   # computer B
   scripts/pipeline.sh search --split test --countries us
   ```

3. **Copy the results to the main computer**, the one that ran Step 5 (train). The
   results are in `artifacts/test/search/`. Copy that folder's contents from each
   helper into the same folder on the main computer, for example:

   ```bash
   rsync -a user@computerB:business-entity-resolution/artifacts/test/search/ artifacts/test/search/
   ```

   (A USB drive works too. Merge the folders; don't replace them.)
4. **On the main computer**, finish the test run and continue from Step 8:

   ```bash
   scripts/pipeline.sh finish-test
   ```

This works because every result file records the settings it was made with. The
main computer refuses files made with different settings, so a mistake can't
silently spoil the output. Keep `configs/default.yaml` identical on all computers.

**Moving a trained model instead:** training can also happen on a different computer
from testing. Copy these two files from the training computer to the same paths on
the test computer:

```
artifacts/stage3_model.joblib
reports/stage3_best.json
```

---

## Running on a Kaggle GPU

The slow step is the Stage 2 candidate search, a sparse matrix product. It can run on
an NVIDIA GPU through CuPy.

- **The GPU helps here:** the Stage 2 search, on both train and test.
- **The GPU doesn't help here:** Stage 3 model training takes about a minute on CPU.

The notebook `notebooks/kaggle_pipeline.ipynb` runs the whole pipeline on Kaggle:

1. **Upload the dataset.** Upload the challenge's `dataset` folder, holding `train/`,
   `test/` and all 7 TSVs, as a private Kaggle dataset.
2. **Create a notebook.** In Kaggle, choose New Notebook → File → Import Notebook,
   and pick `notebooks/kaggle_pipeline.ipynb`.
3. **Set the notebook up:**
   - Add Input: the dataset from step 1.
   - Settings → Accelerator: GPU T4 x2 (or P100).
   - Settings → Internet: On.
   - Private repo only: add a token as the `GITHUB_TOKEN` secret.
4. **Run all.** Then Save Version, so `/kaggle/working` is kept. The outputs are:
   - `submission/matching_results.tsv` and `submission/candidate_pairs.tsv`
   - the trained model
   - `search_test.tar.gz`, which Step 8 onwards can reuse

To use the GPU outside Kaggle, set one environment variable. It doesn't change any
setting or result hash, so files made on the GPU and on the CPU mix freely.

```bash
pip install cupy-cuda12x==13.6.0     # match your CUDA major version
BER_GPU=1 scripts/pipeline.sh search --split test --countries india
```

Kaggle limits to plan around:
- **Session:** 12 hours.
- **Weekly GPU quota:** about 30 hours.
- **RAM:** about 30 GB.
- **Saved output:** 20 GB.

If the full test search won't fit in one session, set `COUNTRIES` in the notebook's
first cell. Then run one country per session and combine the `search_test` archives,
as described in "Using more than one computer".

The GPU keeps the top-k per query exactly like the CPU kernel. A test checks this:
`src/tests/test_gpu_topk.py`, and the notebook runs the same check on the real GPU.
Past that, the float32 sums may differ in the last bit, which can reorder exact ties.

---

## Troubleshooting

| problem | fix |
| --- | --- |
| `missing dataset/...tsv` | Step 3: all 7 files must be in `dataset/train` and `dataset/test` |
| `no trained model: run 'train' first` | Do Step 5, or copy the two model files (see above) |
| `...was written under config_hash X, but this run is Y` | Files from different settings. Make `configs/default.yaml` the same everywhere, or delete that split's `artifacts/<split>/search/` folder and search again |
| The computer freezes or the process is killed | Not enough memory. Close other programs; 16 GB is the minimum |
| A step printed `FAIL` and stopped | Open the report it names (in `reports/`). It says which check failed and the measured value |

---

## Current results

On India validation data the model has not seen:

- **Final score:** macro F0.5 of **0.9496** (was 0.9117 before the
  `experiments/LOG.md` hypotheses H1, H2, H5 and H6). The best possible score with the
  same candidates would be 0.9687.
- **Search:** finds 92% of true matches.
- **Model:** AUC 0.9999.
- **Test search progress:** France is complete. India and US still need Step 7, so
  their rows are currently empty.

---

## How it works (for the curious)

| step | file | what it does |
| --- | --- | --- |
| 0 | `src/stage0_ingest.py` | Reads the TSVs into fast Parquet files and sets aside 10% of training businesses for validation |
| 1 | `src/stage1_normalize.py` | Cleans names (case, legal suffixes like "Pvt Ltd", numbers), addresses (postcode, house number) and countries |
| 2 | `src/stage2_search.py` | For each country, finds similar names and similar addresses using TF-IDF, and also searches in reverse |
| 2m | `src/stage2_merge.py` | Combines the searches, keeps the best 100 candidates per business, and writes `candidate_pairs.tsv` |
| 3 | `src/stage3_model.py` | Scores each candidate pair with a gradient-boosted classifier (55 features), keeps confident matches, and writes `matching_results.tsv` |
| eval | `src/evaluate_layers.py` | The per-layer checks from Step 6 |

Every setting lives in `configs/default.yaml`, with a comment explaining why it has
its value. `scripts/pipeline.sh` just runs `python -m src.run` in the right order. You
can run any single step yourself, for example:

```bash
.venv/bin/python -m src.run --stage 3 --split test --mode full
.venv/bin/python -m src.run --help
```

The full method write-up is in `docs/Documentation.md`.
