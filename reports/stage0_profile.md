# Stage 0 profile

Full mode, config hash `c02ea9c3092b`. Every number here is read from `reports/stage0_metrics_full.json`; gates are in `reports/stage0_gates_full.md` (18 checks, all PASS).

## What the labels look like (train)

- 7,638,365 links over 2,206,821 S1 entities.
- 123,247 singletons (5.585%). An all-empty submission therefore scores 0.056 macro F0.5, which is the floor any baseline must beat.
- Matches per entity: max **11**, and only 571 entities have 10 or more.
- Source mix: {'both': 1776047, 'none': 123247, 's2_only': 143029, 's3_only': 164498}.

## Three findings that change the design

**1. Country never disagrees across a true pair.** 7,638,365 pairs checked, 0 disagree on the raw string (0.000000), 0 after lowercase/trim. The join returned exactly as many rows as there are links (7,638,365 = 7,638,365), so this is a real zero and not a lossy join quietly dropping the awkward rows. Blocking candidate search per country is therefore safe on train, and G1.4's premise holds at 1.000. Two caveats worth keeping: this is measurable only on train, since test has no labels, and a perfect number deserves suspicion — the likeliest explanation is that the dataset was assembled per country. Country stays an open set read from the data, so France needs no code change.

**2. No pool record belongs to more than one S1 entity** (0 records with multiple owners). A winner-take-all assignment in Phase B cannot be wrong for that reason (H2 holds).

**3. About a quarter of the pool matches nothing**: 1,340,997 of S2 (26.6%) and 1,340,857 of S3 (25.4%) belong to no S1 entity. These are pure distractors, and since precision counts double they are where the score will be lost. Retrieval recall is the easier half of this problem.

## Train vs test

| | train | test |
| --- | --- | --- |
| source1 rows | 2,206,821 | 1,732,544 |
| source2 rows | 5,034,616 | 4,887,273 |
| source3 rows | 5,285,603 | 5,082,316 |
| pool records per S1 | 4.6765 | 5.7543 |
| countries | 2 | 3 |

Test carries 1.23x as many pool records per S1 entity as train, so each test query faces more distractors and precision should be expected to come out lower there than anything measured on the validation split (H10).

## Countries, as counted rather than assumed

- train source1: India 883,188, US 1,323,633
- test source1: France 259,452, India 809,986, US 663,106

France appears in test only (259,452 S1 entities, 15.0% of the split) and never in train, which is exactly the case the spec warns about. No country is empty in any file, so the empty-country path is untested by this data and has to be covered by unit tests instead.

## Text and fields


**train**

| source | country | rows | name empty | addr empty | name p50 | addr p50 | addr has digit | addr has 5-6 digit run | non-ASCII |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1 | US | 1,323,633 | 0.0000 | 0.0000 | 22.0 | 34.0 | 1.000 | 0.111 | 0.000 |
| s1 | India | 883,188 | 0.0000 | 0.0000 | 27.0 | 76.0 | 0.913 | 0.004 | 0.001 |
| s2 | US | 3,016,817 | 0.0000 | 0.0368 | 23.0 | 32.0 | 0.902 | 0.121 | 0.067 |
| s2 | India | 2,017,799 | 0.0000 | 0.0287 | 27.0 | 69.0 | 0.913 | 0.012 | 0.448 |
| s3 | US | 3,170,056 | 0.0000 | 0.0350 | 23.0 | 39.0 | 0.913 | 0.121 | 0.068 |
| s3 | India | 2,115,547 | 0.0000 | 0.0307 | 27.0 | 60.0 | 0.901 | 0.011 | 0.366 |

**test**

| source | country | rows | name empty | addr empty | name p50 | addr p50 | addr has digit | addr has 5-6 digit run | non-ASCII |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1 | India | 809,986 | 0.0000 | 0.0000 | 27.0 | 76.0 | 0.913 | 0.004 | 0.001 |
| s1 | US | 663,106 | 0.0000 | 0.0000 | 22.0 | 34.0 | 1.000 | 0.111 | 0.000 |
| s1 | France | 259,452 | 0.0000 | 0.0000 | 19.0 | 48.0 | 0.996 | 0.004 | 0.389 |
| s2 | India | 2,312,565 | 0.0000 | 0.0228 | 28.0 | 69.0 | 0.930 | 0.012 | 0.448 |
| s2 | US | 1,871,330 | 0.0000 | 0.0294 | 24.0 | 32.0 | 0.921 | 0.124 | 0.063 |
| s2 | France | 703,378 | 0.0000 | 0.0306 | 20.0 | 41.0 | 0.931 | 0.005 | 0.424 |
| s3 | India | 2,405,000 | 0.0000 | 0.0246 | 28.0 | 59.0 | 0.919 | 0.011 | 0.368 |
| s3 | US | 1,945,701 | 0.0000 | 0.0284 | 24.0 | 39.0 | 0.929 | 0.123 | 0.064 |
| s3 | France | 731,615 | 0.0000 | 0.0294 | 20.0 | 41.0 | 0.934 | 0.006 | 0.421 |

The non-ASCII column is the cross-script problem in one number: S1 stays in Latin script (its 0.001 non-ASCII share on India rows is accented Latin, not another script), while 45% of S2 India rows and 37% of S3 India rows carry native scripts. A char n-gram cosine between a Latin name and a Devanagari name is structurally zero, so the name retriever alone cannot reach those matches and the address and combined retrievers have to. Measured separately in `reports/script_profile.md`.

## Near-duplicates inside a source

- train s2: 25,060 groups sharing an exact (name, address, country), 50,933 records, largest group 5.
- train s3: 18,381 groups sharing an exact (name, address, country), 37,241 records, largest group 4.
- test s2: 21,909 groups sharing an exact (name, address, country), 44,550 records, largest group 5.
- test s3: 15,861 groups sharing an exact (name, address, country), 32,154 records, largest group 4.

Small enough that exact-duplicate collapsing is not worth the complexity, but it does mean a correct prediction sometimes has to name several near-identical records (H8).

## Deviation from the plan

The plan put profiling in `src/stage0_profile.py`. It is implemented inside `src/verify/verify_stage0.py` instead, because the profile queries read the same DuckDB views the gates build and a separate module would re-register and re-scan the same Parquet files for no benefit. The gates and the profile are still separate functions, and the metrics JSON keys are unchanged.

## Files no longer on disk

With gates G0.1-G0.5 passing, the four large S2/S3 TSVs were deleted to reclaim 1.8 GB (9.7 GB free, up from 7.9 GB), as pre-authorised. They are fully cached in `raw_s{2,3}.parquet` with row counts confirmed by G0.1, and the original zip is untouched. `train_source1.tsv`, `test_source1.tsv` and `train_ground_truth.tsv` are kept: `utils/validate_submission.py` reads `test_source1.tsv`, and the ground truth is the only copy of the labels. The validator's `--check-ids` pass needs `test_source2/3.tsv`; without them it records a warning and skips that one optional check while still enforcing every other rule, so the submission can be re-expanded from the zip if that check is wanted.

