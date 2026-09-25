# Capacity budget (measured, not estimated)

Machine: 12 cores, 15.0 GB RAM total, 3.9 GB available, Python 3.11.16.
Spec section 4 says to assume at least 32 GB RAM and 8+ cores: **RAM is 15.0 GB, below that assumption.**

Free disk at probe time: **8.86 GB**. Extracted TSVs currently occupy 2.35 GB (deletable after the Stage 0 gates pass; the source zip is untouched).

Bytes per row measured by writing 200,000 real rows of train_source2.tsv through the actual writer settings (zstd level 3).

| Artifact | Rows | Bytes/row | Projected GB |
| --- | --- | --- | --- |
| raw_s{1,2,3}.parquet, both splits | 24,229,179 | 40.0 | 0.90 |
| norm.parquet, both splits | 24,229,179 | 88.6 | 2.00 |
| candidates.parquet train (K=100) | 62,000,000 | 11.5 | 0.66 |
| candidates.parquet test (K=100) | 173,254,500 | 11.5 | 1.86 |
| reverse_top.parquet, both splits | 101,449,060 | 5.8 | 0.54 |
| candidate_pairs.tsv (test) | 1,732,545 | - | 2.12 |
| **Total** | | | **8.09** |

Projected total **8.09 GB** against **8.86 GB** free (DOES NOT FIT with safety margin).

Train query count is 620,000 (all ~220,000 val S1 plus a 400,000-entity seed-42 sample of fit S1), not all 2,206,822, so train candidates cost a fraction of the full-split figure. Test uses every S1 entity because the submission requires one row each.

## Decision (Task 0 step 9)

The projection does not clear the 85% safety margin, so the ladder is applied:

1. **`candidates.parquet` is partitioned by country and written streaming** (already
   the design), so no full candidate set is ever held in memory.
2. **After the Stage 0 gates pass, the four large extracted S2/S3 TSVs are deleted**
   (`train_source2`, `train_source3`, `test_source2`, `test_source3` = 1.92 GB),
   freeing enough headroom for the rest of the run. Everything they contain is
   already in `raw_s{2,3}.parquet`. The `source1` TSVs and `train_ground_truth.tsv`
   are **kept**, because `utils/validate_submission.py --test-dir dataset/test`
   reads `test_source1.tsv` to list the entities a submission must cover.
   The original `6ab10eb3b23ba_student_resource.zip` is never touched, so a full
   re-extract is always possible.
3. Not needed and therefore **not applied**: int32 surrogate IDs in
   `candidates.parquet`. The frozen contracts stay exactly as specified.

Resulting headroom: 8.86 GB free + 1.92 GB reclaimed = 10.78 GB against 8.09 GB
projected. `candidate_pairs.tsv` (2.12 GB) is the single largest artifact and is a
required output; it is written last.
