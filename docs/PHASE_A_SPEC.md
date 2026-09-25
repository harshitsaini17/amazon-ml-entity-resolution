# Business Entity Resolution — Phase A Spec

Sep 25, 2026&#32;

## 1. Instructions for the agent

Build Phase A only: Stage 0 (ingest and profile), Stage 1 (normalize), Stage 2 (two-way candidate search) and Stage 2b (heuristic baseline), then write the Phase A report and stop. Stages 3 and 4 (the LightGBM model and the per-entity decision layer) are described for context only; do not build them.

Work in this order and do not skip a gate:

1. Read this whole spec before writing code.
2. For each stage: implement, run in `--mode dev`, run its `verify` command, check every gate, then run in `--mode full`.
3. If a gate fails, do not continue to the next stage. Write what failed, what you tried and the numbers into `reports/BLOCKERS.md`, then stop and report.
4. After Stage 2b passes, assemble `reports/PHASE_A_REPORT.md` exactly as described in section 11, then stop.

Non-negotiable rules:

- **No external data.** No network calls anywhere in `src/` at run time: no geocoding, no business registries, no APIs, no web lookups. Downloading pip packages at setup time is fine.
- **Country is an open set.** Never hard-code, filter or one-hot encode to {US, India}. Test contains France, which is absent from train. Every code path must work for any country string.
- **Never modify raw TSVs.** Read them once, cache to Parquet, and work from the cache.
- **Licenses.** Any model must be MIT or Apache 2.0 and at most 8B parameters. Phase A needs no neural model.
- **Determinism.** Fixed seeds, sorted outputs. Re-running a stage must produce identical outputs.
- **Report honestly.** Never round a failed gate into a pass. If a number looks too good (for example, recall of 1.000), check for leakage and say so.
- **Unsupervised use of test records is allowed** (IDF weights, token frequencies, learned suffixes computed from test). Test has no labels; never invent or infer any.

## 2. Problem, data and metric

For every Source 1 (S1) business, find all Source 2 (S2) and Source 3 (S3) records that describe the same real-world business, or return an empty list. S1 is deduplicated; S2 and S3 are noisy and may hold several records per business.

**Fields** (all files, tab-separated): `entity_id` (prefix S1-, S2- or S3-), `business_name`, `business_address`, `country`. Ground truth `train_ground_truth.tsv`: `source1_entity_id`, `matched_entity_ids` (comma-separated, empty for singletons).

**Expected scale.** Figures published by other teams; Stage 0 must re-count and report any difference (a difference of 1 is usually a header row).

| File | Train rows | Test rows |
| --- | --- | --- |
| source1 | 2,206,822 | 1,732,545 |
| source2 | 5,034,617 | 4,887,274 |
| source3 | 5,285,604 | 5,082,317 |
| ground\_truth | 2,206,822 | none |

Reported label totals: 7,638,365 links in train; 123,247 S1 entities (5.6%) have no match. The zip is about 1.1 GB; the seven TSVs total about 2.5 GB uncompressed.

**Metric.** F0.5 per S1 entity, then averaged over all S1 entities, singletons included. Precision counts twice as much as recall.

```latex
F_{0.5} = \frac{1.25 \cdot P \cdot R}{0.25 \cdot P + R}
```

Edge cases the scorer must implement exactly: true list empty and predicted empty = 1.0; true list empty and anything predicted = 0.0; true list non-empty and predicted empty = 0.0. Spec example: predicted {S2-00047, S2-00193, S3-00812}, truth {S2-00047, S3-00812} gives 0.714.

**Output files** (Phase A produces the candidate file and a baseline matching file): `matching_results.tsv` with `source1_entity_id` and `matched_entity_ids`; `candidate_pairs.tsv` with `source1_entity_id` and `candidate_entity_ids`. One row per test S1 entity, IDs comma-separated with no spaces or quotes, no duplicates within a list, only S2/S3 IDs that exist in test, matches a subset of candidates. Validate with `python3 utils/validate_submission.py --matching ... --candidate ... --test-dir dataset/test`.

## 3. Full solution design

The design keeps the proven core (parallel retrieval plus a gradient-boosted classifier) and adds a few cheap fixes for known failure risks. Phase A builds and measures the first half; Phase B builds the model and decision layer after we review the Phase A report.

```mermaid
flowchart TD
  S0[Stage 0: ingest and profile] --> S1[Stage 1: clean text for any country]
  S1 --> S2[Stage 2: two-way search, name + address]
  S2 --> S2b[Stage 2b: heuristic baseline]
  S2 --> S3[Stage 3: features + LightGBM, Phase B]
  S3 --> S4[Stage 4: per-entity decision, Phase B]
  V[Validation: country swap + test-like distractors] -.-> S4
```

| Stage | Phase | What it produces | Risks it addresses |
| --- | --- | --- | --- |
| 0. Ingest and profile | A | Parquet cache, data profile | Country label variants; one-owner validity |
| 1. Clean text | A | Normalized fields, learned suffixes, address vagueness, name commonness | France breaking hand-written rules; format differences |
| 2. Two-way search | A | Candidate pairs with provenance, recall report | Boundary losses; missed true owners; train/test candidate mismatch |
| 2b. Heuristic baseline | A | Validated submission files, baseline F0.5 | Scorer and format correctness |
| 3. Features + LightGBM | B | Match probability per pair | Chain names; vague addresses; number conflicts; source-specific noise |
| 4. Per-entity decision | B | Final match lists | Single global threshold; ambiguous owners |

Failure hypotheses referenced by ID throughout this spec:

| ID | Hypothesis |
| --- | --- |
| H1 | A single global threshold is wrong for a per-entity metric (first match should need less confidence than extra matches) |
| H2 | One-owner assignment turns blocking misses into false matches; test has more records with no owner than train |
| H3 | Fixed address groups lose matches at boundaries and explode in dense addresses (malls, registered-agent addresses) |
| H4 | Rules tuned for India and the US fail silently on France |
| H5 | Two precise addresses in different formats look like a real conflict |
| H6 | Name and address blockers fail on the same records, so union recall is lower than expected |
| H7 | Training candidates generated differently from test candidates |
| H8 | Near-duplicates within S2/S3 multiply false positives |
| H9 | Country labels are inconsistent ("France" vs "FR" vs blank) |
| H10 | S2 and S3 have different noise profiles |

## 4. Tech stack and efficiency

Use Polars for data processing, Parquet as the cache format, DuckDB for verification queries, and sparse matrix top-k search for candidate retrieval. Avoid pandas on full-size data; it is single-threaded and memory-hungry at 12M+ rows.

| Tool | Used for | Why |
| --- | --- | --- |
| Polars (lazy API) | Reading TSVs, normalization, joins, aggregations | Multi-threaded, fast TSV reader, vectorized string functions |
| Parquet (zstd) | Cache after Stage 0 and every later stage | Reads 5 to 10 times faster than TSV; column pruning |
| DuckDB | Every `verify` query (recall, distributions, joins against 7.6M labels) | SQL directly on Parquet, spills to disk instead of running out of memory |
| scikit-learn `TfidfVectorizer` / `HashingVectorizer` + `TfidfTransformer` | Character n-gram vectors for names and addresses | Standard, float32, sparse |
| sparse\_dot\_topn | Top-k cosine search between sparse matrices, chunked and multi-threaded | Avoids building the full similarity matrix |
| rapidfuzz | Pairwise string similarity in checks and the Stage 2b baseline | C++ speed, MIT licensed |
| psutil | Peak memory logging per step | Needed for the runtime table in the report |
| pytest | Unit tests (scorer, normalization, output format) |  |

**Reading the TSVs correctly** (the most common silent bug):

- `separator="\t"`, `quote_char=None` (addresses can contain quote characters), every column read as string (`infer_schema=False` or an explicit Utf8 schema).
- Do not convert strings like "NA", "None" or "null" into missing values; a business may literally be called that. Only a truly empty field is missing.
- `encoding="utf8-lossy"`; count and report any replaced characters and any rows with the wrong number of fields.

**Memory and speed rules:**

- Process retrieval per country: the search space is only within a country, and it keeps matrices small.
- Use float32 values and int32 indices for all sparse matrices. Free matrices between steps.
- Chunk queries (start at 100,000 query rows per chunk; tune to memory).
- If the character n-gram vocabulary for a country is too large for memory, switch that field to `HashingVectorizer` with 2^22 features followed by `TfidfTransformer`. Record which option was used.
- Assume a machine with at least 32 GB RAM and 8+ cores. Log the machine spec (cores, RAM, OS) at the top of every run log.
- Log wall time and peak memory for every step.

**Environment:** Python 3.11. Put the exact installed versions in `requirements.txt` (from `pip freeze`, filtered to what the code imports). Add `lightgbm` only in Phase B.

## 5. Repo layout and conventions

The repo mirrors the required submission package so the final zip needs no restructuring. Every stage has a `run` step and a separate `verify` step, and every `verify` writes machine-readable metrics plus a pass/fail line per gate.

```
business_entity_resolution/
  README.md                # exact reproduction steps
  requirements.txt         # pinned
  configs/default.yaml     # all paths, k values, thresholds, seeds
  dataset/                 # not committed: train/ and test/ TSVs from student_resource
  utils/validate_submission.py   # official validator, unmodified
  src/
    run.py                 # CLI entry point
    config.py  io_utils.py  metrics.py
    stage0_ingest.py  stage0_profile.py
    stage1_normalize.py  stage1_suffixes.py  stage1_address_quality.py
    stage2_vectorize.py  stage2_search.py  stage2_merge.py
    stage2b_baseline.py
    verify/  verify_stage0.py  verify_stage1.py  verify_stage2.py  verify_stage2b.py
    tests/   test_metrics.py  test_normalize.py  test_outputs.py
  artifacts/{train,test}/  # not committed: Parquet outputs of each stage
  reports/                 # committed: metrics JSON, summaries, samples, PHASE_A_REPORT.md
  output/                  # matching_results.tsv, candidate_pairs.tsv
```

**CLI** (one entry point, stages are idempotent and read the previous stage's Parquet):

```
python -m src.run --stage 0|1|2|2b --split train|test --mode dev|full
python -m src.run --verify 0|1|2|2b --mode dev|full
python -m src.run --report          # assembles reports/PHASE_A_REPORT.md
```

**Per-stage outputs in `reports/`:**

- `stageN_metrics_{mode}.json`: every number named in that stage's checks, with the exact key names given in this spec.
- `stageN_gates_{mode}.md`: one line per gate: gate ID, threshold, measured value, PASS or FAIL.
- `stageN_samples/`: small TSV samples for eyeballing (never more than 200 rows per file).
- `run_log.md`: appended per run: timestamp, git commit hash, command, mode, machine spec, wall time and peak memory per step.

**Code conventions:** all parameters come from `configs/default.yaml` (no magic numbers in code); seeds fixed at 42; outputs sorted by `entity_id`; every function that touches full data logs row counts in and out.

## 6. Validation split, run modes and metric

Hold out 10% of train S1 entities as the validation set, and always search them against the full train S2/S3 pool, so validation faces the same distractors test will.

**Split rule.** `val` = train S1 entities where `int(hashlib.md5(entity_id.encode()).hexdigest(), 16) % 100 < 10`; the rest are `fit`. The split is by S1 entity, never by pair. The S2/S3 pool is not split: every train S2/S3 record stays searchable, because in test the matches of other entities are the distractors. Write the split to `artifacts/train/split.parquet` (`entity_id`, `split`).

Check that the split is representative: for `val` vs `fit`, report country shares, singleton share and match-count-bucket shares. Each must be within 1 percentage point.

**Run modes:**

| Mode | Queries | Search pool | Use |
| --- | --- | --- | --- |
| `dev` | 50,000 random `val` S1 entities (fixed seed) | All true matches of those queries plus a random 25% of the other S2/S3 records in their countries | Fast iteration. Numbers are optimistic (fewer distractors) and every dev report must say so |
| `full` | All `val` S1 entities (about 220,000) | Entire train S2/S3 pool | Authoritative. All gates are judged on full-mode numbers |
| `test` | All test S1 entities | Entire test S2/S3 pool | Produces the submission files |

Unsupervised statistics (IDF weights, token and name frequencies, learned suffixes) are computed per split on all three sources of that split: train statistics from train records, test statistics from test records.

**Metric module** (`src/metrics.py`):

- `macro_f05(pred: dict[str, set], truth: dict[str, set]) -> float`, averaged over every S1 in `truth`. An S1 missing from `pred` counts as an empty prediction.
- `f05_breakdown(...)` returns: overall macro F0.5; macro F0.5 on singletons only; macro F0.5 on non-singletons only; pair-level precision and recall; share of non-singleton entities with an empty prediction; share of singletons with a non-empty prediction.
- Unit tests in `tests/test_metrics.py`: the spec example returns 0.714 (to 3 decimals); empty/empty = 1.0; empty truth with a prediction = 0.0; non-empty truth with an empty prediction = 0.0; perfect prediction = 1.0.

**Gate G6.1:** all metric tests pass before any stage reports an F0.5 number.

## 7. Stage 0: ingest and profile

Stage 0 loads every file once into Parquet, proves the data is intact, and measures the label and field distributions that later decisions depend on.

**Steps:**

1. Read the seven TSVs with the settings in section 4. Write `artifacts/{split}/raw_s{1,2,3}.parquet` with columns `entity_id`, `source` (1, 2 or 3, taken from the prefix), `name_raw`, `address_raw`, `country_raw`.
2. Explode the ground truth into `artifacts/train/gt_links.parquet` (`s1_id`, `match_id`, `match_source`) and `artifacts/train/gt_entities.parquet` (`s1_id`, `n_matches`, `n_s2`, `n_s3`, `is_singleton`).
3. Create the validation split (section 6).
4. Run the profile queries below in DuckDB and write `reports/stage0_metrics_full.json`.

**Integrity gates** (all must pass):

| Gate | Check | Pass condition |
| --- | --- | --- |
| G0.1 | Row count per file vs section 2 table | Within 1 of expected; exact counts reported |
| G0.2 | Rows with the wrong number of fields, or replaced characters | 0 malformed rows; replaced-character count reported |
| G0.3 | `entity_id` unique within each file; prefix matches file; no ID in two files | 0 violations |
| G0.4 | Every train S1 appears exactly once in ground truth | 0 missing, 0 duplicated |
| G0.5 | Every matched ID exists in train S2/S3; no S1- IDs; no duplicate IDs within a list | 0 violations |

**Profile metrics** (reporting only, no pass/fail; JSON key in brackets):

- Labels: total links \[`gt.links`\]; singleton count and share \[`gt.singletons`\]; matches-per-entity histogram with buckets 0, 1, 2, 3, 4, 5 to 9, 10 to 19, 20+ and the maximum \[`gt.match_hist`\]; the same histogram for S2-only and S3-only matches; share of entities matched in S2 only, S3 only, and both \[`gt.source_mix`\]. All of this also split by country.
- One-owner check (H2): number of S2/S3 IDs that appear in more than one ground-truth list \[`gt.multi_owner_ids`\], with 20 examples in `stage0_samples/multi_owner.tsv`. If this is above 0, flag in the report that one-owner assignment is not safe.
- Unowned records (H2): share of train S2 and S3 records not in any ground-truth list, per source and country \[`pool.unowned_share`\]. Ratio of (S2+S3) to S1 records per country for train and for test \[`pool.ratio`\]. Estimated test unowned share, assuming test has the same matches per entity as train \[`pool.test_unowned_est`\].
- Countries (H9): every distinct raw `country` value with counts, per file and split \[`country.values`\]; empty-country counts; countries in test that are absent in train. Share of ground-truth links where the S1 country differs from the match's country, raw and after trim plus casefold \[`country.cross_pair_share`\], with every such pair (up to 200) in `stage0_samples/cross_country_pairs.tsv`.
- Field quality, per source and country: empty rate for name and address; length in characters and tokens (p5, p50, p95); share of addresses containing any digit, a 5 to 6 digit group, and a 4-digit group; share of records with non-ASCII characters \[`fields.*`\].
- Within-source duplicates (H8): number of S2 and S3 records whose raw (name, address, country) is identical to another record in the same source; size distribution of those duplicate groups \[`dups.*`\].
- Difficulty preview (H10): for true pairs, share with identical raw name, identical raw address, and both; distribution (p10, p25, p50) of rapidfuzz `token_set_ratio` on raw name and raw address, split by S2 vs S3 and by country \[`pairs.raw_sim`\].

**Samples** to write in `reports/stage0_samples/`: 100 random true pairs per country, side by side (S1 name and address next to match name and address); 30 true pairs from each match-count bucket; 100 random test records per country that is absent in train; 50 records per source with an empty address.

## 8. Stage 1: clean text for any country

Stage 1 turns raw fields into comparable forms and adds three signals the later stages need: learned legal suffixes, address vagueness and name commonness. It must use only language-independent logic plus small, configurable word lists, so it works on France without changes.

**Output:** `artifacts/{split}/norm.parquet`, one row per record from all three sources:

| Column | Meaning |
| --- | --- |
| `entity_id`, `source`, `country` | `country` = normalized country label |
| `name_norm` | Full normalized name |
| `name_core` | `name_norm` minus droppable legal suffixes and prefixes; falls back to `name_norm` if it would become empty |
| `name_legal` | The stripped suffix/prefix tokens, space-joined |
| `name_numerals` | Digits and standalone roman numerals I to XX found in the name |
| `address_norm` | Full normalized address |
| `digit_groups` | List of all digit sequences in the address, in order |
| `postcode_guess` | Last 5 or 6 digit group in the address, else null |
| `house_number` | First 1 to 4 digit group in the address, else null |
| `addr_tier` | `empty`, `vague`, `partial` or `clear` |
| `addr_landmark` | True if the address contains a landmark word |
| `name_freq` | Records with the same `name_core` in the same country and split, all sources |
| `name_freq_s1` | Same count within S1 only (chain indicator) |

**Steps:**

1. **Country labels (H9).** Trim, collapse spaces, casefold, strip accents. Merge values that become identical. Do not merge anything else automatically (for example "fr" and "france"); list all remaining distinct values in the report for a human decision.
2. **Text normalization** (same function for names and addresses): Unicode NFKD, remove combining marks, casefold, replace `&` with `and`, replace every non-alphanumeric character with a space, collapse spaces. Keep digits.
3. **Abbreviations.** Apply one small token map from `configs/default.yaml`, the same way on both sides so direction does not matter. Names: corporation to corp, limited to ltd, private to pvt, company to co, incorporated to inc. Addresses: road to rd, street to st, avenue and av to ave, boulevard and bd to blvd, lane to ln, building to bldg, near and nr to near, opposite and opp to opp. Do not expand ambiguous tokens such as "st" (street or saint).
4. **Learned suffixes and prefixes (H4).** Per country and split, count the last 1, 2 and 3 tokens of `name_norm` across all sources, and the first 1 and 2 tokens. A tail or head n-gram is a candidate if it ends at least max(50, 0.05% of the country's names) names. Candidates mix legal forms ("pvt ltd", "llc", "sarl") with business descriptors ("traders", "restaurant"); only legal forms should be stripped. Mark a candidate droppable as follows:
   - Countries with labels (train): droppability = share of true pairs where the S1 name has the candidate and the matched name lacks it, or the reverse. Droppable if droppability is at least 0.3.
   - Countries without labels (test-only): droppable if the candidate is at most 5 characters per token and appears as a tail in names from at least 20 different first tokens.
   - Strip droppable n-grams from the end repeatedly, longest first, then from the start once.
5. **Numbers.** Extract `digit_groups`, `postcode_guess`, `house_number` and `name_numerals` as defined above. No country-specific postcode formats.
6. **Address vagueness (version 1, to be evaluated).** Landmark words come from a configurable list: near, opp, behind, beside, next, adjacent, facing, front, pres, cote, face, derriere. Content tokens = address tokens that are not landmark words and not the country name. Tiers:
   - `empty`: no address.
   - `vague`: no digits, and either a landmark word or at most 3 content tokens.
   - `clear`: a `house_number`, at least 3 content tokens, and either a `postcode_guess` or at least 5 content tokens.
   - `partial`: everything else.
7. **Name commonness.** Compute `name_freq` and `name_freq_s1`.

**Checks** (`--verify 1`). "Hard negatives" below = for each `val` S1 entity, 5 random records from S2/S3 in the same country that share at least one `name_norm` token with it but are not true matches.

| Gate | Check | Pass condition |
| --- | --- | --- |
| G1.1 | Rows in = rows out, per file | Exact |
| G1.2 | Share of names where stripping would empty `name_core` | Below 0.5% (fallback applied either way) |
| G1.3 | ROC AUC separating `val` true pairs from hard negatives, using rapidfuzz `token_set_ratio`: raw vs normalized name, raw vs normalized address, and `name_core` | Normalized AUC at least raw AUC minus 0.002, for name and address |
| G1.4 | Share of true pairs with equal normalized country | At least 99.9%. If lower, stop: country cannot be a hard filter |

Report-only metrics for Stage 1:

- Share of true pairs with exactly equal name and address, raw vs normalized.
- The learned suffix and prefix lists per country: top 50 with frequency, droppability, and droppable yes or no. Full list for test-only countries.
- Tier distribution by source and country; joint tier table for true pairs (S1 tier by match tier).
- H5: among true pairs where both addresses are `clear`, the share with normalized address `token_set_ratio` below 60, plus 100 examples.
- Postcode status for true pairs and for hard negatives, per country: both present and equal, both present and different, one missing, both missing. The same for `house_number`.
- Name commonness: distribution of `name_freq` and `name_freq_s1`; share of S1 entities whose `name_core` appears at least twice in S1 of the same country; share of true pairs whose `name_freq` is at least 10.
- Test-only countries: tier distribution, digit-group length distribution, and 100 normalized examples beside their raw values.

## 9. Stage 2: two-way candidate search

Stage 2 finds, for every S1 entity, a capped list of plausible S2/S3 records using name and address similarity in both directions, within the same country. Its main output number is recall: the share of true pairs that survive into the candidate list, which caps everything later.

**Vectors** (per country and split; fit on S1, S2 and S3 records of that country together):

- Name: `TfidfVectorizer(analyzer="char_wb", ngram_range=(3,3), min_df=2, sublinear_tf=True, dtype=float32)` on `name_core`.
- Address: the same settings on `address_norm`. Records with `addr_tier = empty` get a zero vector.
- Combined: horizontally stack sqrt(0.5) times the name vector and sqrt(0.5) times the address vector. The dot product of two combined vectors equals the average of name cosine and address cosine, so one search covers both fields.

**Retrievers** (all within one country; top-k by cosine using sparse\_dot\_topn, queries chunked):

| ID | Direction | Vector | Default k | Purpose |
| --- | --- | --- | --- | --- |
| R1 | S1 to S2/S3 | Name | 50 | Typos, abbreviations, reordered names |
| R2 | S1 to S2/S3 | Address | 50 | DBA or trade names at the same address. Skipped for empty addresses |
| R3 | S1 to S2/S3 | Combined | 50 | Best single ranking when both fields are usable |
| R4 | S2/S3 to S1 | Combined | 5 | Reverse search: puts each record's likely true owner in the candidate set (H2) |

R4 searches every S2/S3 record against all S1 records of the country, not only the query subset, because the competing owners must be visible. Store its result as `artifacts/{split}/reverse_top.parquet` (`cand_id`, `s1_id`, `cos_comb`, `rank`); Phase B uses it for the runner-up-gap feature.

**Merge and cap.** Per S1: take the union of all retriever hits. Always keep the top 10 of each forward retriever and every R4 hit. Fill the rest up to `K_total` (default 100) by `cos_comb`, descending. Compute `cos_name`, `cos_addr` and `cos_comb` for every kept pair, including pairs a retriever did not return, so caps can be re-evaluated later without searching again.

**Output:** `artifacts/{split}/candidates.parquet` with `s1_id`, `cand_id`, `cand_source`, `country`, `cos_name`, `cos_addr`, `cos_comb`, `rank_r1`, `rank_r2`, `rank_r3` (null when not returned), `hit_r4`, `rev_rank`, `final_rank`, plus the config hash in Parquet metadata. For the test split also write `output/candidate_pairs.tsv` in the required format.

Run Stage 2 on the whole train split (`fit` and `val` S1 together), not only on `val`, so Phase B trains on candidates made by exactly the same code and config as test (H7). Search at the largest k in the tuning grid once, then evaluate smaller k and `K_total` values from the stored ranks in DuckDB.

**Gates** (judged on `val`, full mode):

| Gate | Check | Pass condition |
| --- | --- | --- |
| G2.1 | Every query S1 has a candidate row (possibly empty); all IDs valid; no duplicate pairs; candidate country equals S1 country | 0 violations |
| G2.2 | Pair recall at the chosen config | PASS at 0.97 or above. WARN from 0.95 to 0.97: continue and flag. FAIL below 0.95: stop and report |
| G2.3 | Candidates per S1 | Mean at most `K_total`; maximum at most `K_total` plus R4 hits, hard cap 150 |
| G2.4 | Train and test candidates use the same code and config (H7) | Config hashes equal |
| G2.5 | Runtime | Full test run finishes on the available machine; projected time reported from the dev run before starting |

**Report-only metrics:**

- Recall curve: pair recall at `K_total` of 10, 25, 50, 100 and 150, for each retriever alone and for the union. Write it to `stage2_samples/recall_curve.csv`.
- Entity-level recall for non-singleton `val` entities: share with all matches retrieved, at least one retrieved, and none retrieved. "None retrieved" entities are guaranteed to score 0.
- Recall broken down by country, source (S2 vs S3), match-count bucket, the match's `addr_tier`, `name_freq` bucket (1, 2 to 9, 10 to 99, 100+), and postcode status.
- Unique contribution (H6): share of retrieved true pairs found only by R1, only by R2, only by R3, and only by R4. Share of true pairs missed by every retriever.
- Missed pairs: `cos_name` and `cos_addr` distributions of missed true pairs (compute them directly), their tier mix, and 200 examples side by side.
- Reduction ratio: total candidates divided by the sum over countries of (queries times pool size).
- Singleton preview (H1): candidates per S1 and the top-1 `cos_comb` distribution (p10, p50, p90) for singletons vs non-singletons.
- Owner check (H2): for each `val` true pair, the rank of the true S1 in the match's R4 list (1, 2 to 5, absent). Share of true pairs where a different S1 outranks the true one. For unowned pool records: the average number of S1 candidate lists they appear in and their best `cos_comb`.
- Dense addresses (H3): distribution of how many pool records share one `address_norm` per country; the 20 largest groups with counts; recall and candidate counts for S1 entities whose address is in a group of 50 or more.
- Tie mass (H8): per S1, the number of candidates within 0.02 of the top `cos_comb`; distribution for singletons and non-singletons.
- Test split (per country, including test-only countries): candidates per S1, top-1 `cos_comb` distribution, and share of S1 with top-1 `cos_comb` below 0.5, compared side by side with the train countries (H4 drift).

## 10. Stage 2b: heuristic baseline and first submission

Stage 2b turns candidates into matches with simple scores and rules, to prove the scorer and output format end to end, give a first leaderboard entry, and test hypothesis H1 before any model exists.

**Scores** (per candidate pair):

- `S_A` = `cos_comb`.
- `S_B` = average of rapidfuzz `token_set_ratio` on `name_core` and on `address_norm`, divided by 100. If either address is empty, use the name score alone.

**Decision rules:**

| ID | Rule | Parameters searched |
| --- | --- | --- |
| D1 | Keep every candidate with score at least t | t from 0.30 to 0.95, step 0.025 |
| D2 | Keep the top candidate if its score is at least t1. Keep further candidates only if the score is at least t2 and at least a times the top score | t1 and t2 on the same grid with t2 at least t1; a in {0.80, 0.90, 0.95} |
| D3 | D2, then one-owner: each S2/S3 record stays only with the S1 where it scored highest. Skip D3 if Stage 0 found multi-owner IDs | Same as D2 |

Tune each score and rule combination on `val` (full mode) by macro F0.5. For the best of each, report the full `f05_breakdown`, plus F0.5 per country.

**Submission.** Apply the overall best combination to the test candidates and write `output/matching_results.tsv`. Run the official validator on both output files.

**Gates:**

| Gate | Check | Pass condition |
| --- | --- | --- |
| G2b.1 | Official validator on test outputs | Prints PASS |
| G2b.2 | Every predicted ID is in that S1's candidate list | 0 violations |
| G2b.3 | Best `val` macro F0.5 beats the all-empty baseline (which scores the singleton share, about 0.056) | Clearly higher; report both |

**Report-only metrics:** the results table for every score and rule combination (best parameters, macro F0.5, singleton F0.5, non-singleton F0.5, pair precision, pair recall); the F0.5 gain of D2 over D1 and of D3 over D2 (direct evidence for H1 and H2); for test, per country: average predicted matches per S1 and share of empty predictions, next to the same numbers on `val`. If the user uploads the file, record the public leaderboard score in `run_log.md`.

## 11. The Phase A report

The agent's final deliverable is two files, `reports/PHASE_A_REPORT.md` and `reports/phase_a_metrics.json` (all stage metrics merged), which will be reviewed to design Phase B. The report must be readable on its own, without access to the data.

**Format rules:**

- Markdown with tables only (no images). At most about 60 KB.
- Every number labelled with its mode (dev or full) and split. Decimals to 3 places; counts with thousands separators.
- Every number in the report also exists in the JSON under the key named in this spec.
- Sample tables at most 20 rows each; business names and addresses only inside those samples.
- Findings stated plainly, including failures and anything that looks wrong.

**Required sections, in this order:**

1. **Run header:** date, git commit, machine (cores, RAM, OS), modes run, total wall time, peak memory.
2. **Gate summary:** one table with every gate (G0.1 to G2b.3, G6.1): threshold, measured value, PASS, WARN or FAIL.
3. **Hypothesis checklist:** one row per hypothesis H1 to H10 with the measured evidence (the specific numbers), a verdict (supported, not supported or inconclusive), and the section where the detail is.
4. **Data profile:** file counts, match-count histogram, singleton share, source mix, country values, unowned shares and the train vs test pool ratio, within-source duplicates, raw similarity of true pairs by source.
5. **Normalization:** the G1.3 AUC table (raw vs normalized), exact-equality rates, learned suffix lists (top 20 per country; full list for test-only countries), tier distributions, the H5 table, postcode and house-number status tables, name commonness.
6. **Candidate search:** the recall curve table, entity-level recall, recall breakdowns, unique contribution per retriever, missed-pair analysis, reduction ratio, singleton preview, owner check, dense addresses, tie mass, test-split drift by country, runtime per retriever.
7. **Baseline:** the results table for all score and rule combinations, the D2 vs D1 and D3 vs D2 gains, per-country F0.5, test prediction statistics, and the leaderboard score if uploaded.
8. **Surprises and anomalies:** anything unexpected, suspected leakage, data errors, or gates that passed suspiciously easily.
9. **Open questions for a human:** for example, which country labels to merge.
10. **Suggestions for Phase B:** at most 10 bullets, clearly marked as the agent's suggestions.
11. **Appendix samples** (20 rows each): true pairs per country; missed true pairs; H5 examples (both addresses clear but dissimilar); multi-owner examples; test-only-country records raw vs normalized; the 5 largest dense-address groups.

## 12. Done criteria and scope

Phase A is done when every item below is checked; then the agent stops and hands over the report.

- [ ] All gates in sections 6 to 10 are PASS, or WARN with the reason written in the report
- [ ] `pytest` passes (metric, normalization and output-format tests)
- [ ] Stages 0 to 2b have run in full mode on train (`val` evaluated) and on test
- [ ] `output/candidate_pairs.tsv` and `output/matching_results.tsv` pass the official validator
- [ ] A fresh clone plus a clean virtual environment plus the README commands reproduces both output files
- [ ] A search of `src/` finds no network libraries or calls (requests, urllib, http, socket)
- [ ] `reports/PHASE_A_REPORT.md` and `reports/phase_a_metrics.json` are complete per section 11

**Out of scope for Phase A** (do not build): the LightGBM model and pair features; cross-encoders, embedding models or LLMs; the per-entity expected-F0.5 decision; country-swap validation; near-duplicate clustering. These are Phase B, designed after the report is reviewed.

**Frozen contracts.** Phase B will build on these files, so keep their names and columns stable, and document any unavoidable change in the report: `norm.parquet`, `split.parquet`, `gt_links.parquet`, `gt_entities.parquet`, `candidates.parquet`, `reverse_top.parquet`. Phase B will add `features.parquet` keyed by (`s1_id`, `cand_id`).

**Sources** for the expected data counts and design references:

- [TeenTornado/business-entity-resolution-2026](https://github.com/TeenTornado/business-entity-resolution-2026) (file row counts)
- [Harshit-ambati/Business\_Entity\_Resolution](https://github.com/Harshit-ambati/Business_Entity_Resolution) (label totals and singleton share)
- [aj005px/Business-Entity-Resolution](https://github.com/aj005px/Business-Entity-Resolution) (country filter finding; recall around 96.7% at about 75 candidates)
- [DYNAMOatGHUB/Business\_Entity\_Resolution](https://github.com/DYNAMOatGHUB/Business_Entity_Resolution) (multi-blocker design; license-safe model choices)
