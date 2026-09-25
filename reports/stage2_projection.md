# Stage 2 runtime projection (gate G2.5)

**Status: G2.5 FAILS as configured.** Full Stage 2 search over both splits projects
**~215 h** with `configs/default.yaml` as committed, and **~76 h** with the `max_df`
pruning described below. Neither fits the 26 Sep 14:00 IST time-box (11.2 h remaining
at the time of writing) or the 27 Sep 23:59 IST deadline (~45 h).

No full run has been started. Per the plan, this projection is written first.

## How this was measured, and why not from a dev run

Search cost is driven by how many pool records share an n-gram with the query, so a
run against a sampled pool cannot be scaled to a full pool by any fixed factor. The
earlier dev attempt confirmed that the hard way: R1/india finished a 25 % pool in
~2.5 min while R2/india had not finished the same 25 % pool after 10 min.

`scripts/calibrate_stage2.py` instead measures a small number of queries against the
**full** pool. That is sound in the query dimension — chunks are independent, so
per-query cost times query count is a projection, not an extrapolation — and the pool
dimension, the one that cannot be sampled, is never sampled.

Measured on test/france (the smallest group: 259,452 S1 queries, 1,434,993 pool
records), 200 queries per retriever, `threads: 12` on 12 cores, RAM 11.37 GB available:

| `max_df` | name vocab | addr vocab | R1 ms/q | R2 ms/q | R3 ms/q | R4 ms/q | france total |
|---|---|---|---|---|---|---|---|
| 1.0 (as committed) | 16,934 | 12,051 | 9.22 | 36.30 | 44.43 | 2.36 | **7.45 h** |
| 0.1 | 16,917 | 11,973 | 6.49 | 10.47 | 16.05 | 0.61 | **2.65 h** |
| 0.03 | 16,827 | 11,839 | 2.27 | 3.53 | 5.65 | 0.33 | **0.98 h** |

Peak RSS stayed at 2.07 GB across all three, so memory is not the binding constraint
here; time is.

## What the pruning actually does

`max_df` removes n-grams that occur in more than that fraction of records. The
mechanism is sharper than "smaller vocabulary": at `max_df=0.1` the address vocabulary
drops by only 78 terms out of 12,051 (0.6 %), while address matrix density falls from
30.4 to 16.4 nnz/row and R2 gets 3.5× faster. A few dozen near-zero-IDF n-grams — the
`" ro"`, `"oad"`, `" st"` fragments that `char_wb` generates from every street address —
carry roughly half the kernel cost and almost none of the cosine, because sublinear
TF-IDF has already weighted them to near zero. Removing them changes what the kernel
does, not meaningfully what it scores.

That argument stops holding at `max_df=0.03`: R1 returned 9,950 hits where 200 queries
× k=50 should give 10,000, so at least one query retrieved nothing at all. Pruning has
started removing the only n-grams some records had. **0.03 is past the safe point**;
0.1 retrieved a full 10,000 on every retriever.

## Per-group projection at `max_df=0.1`

Forward cost per query scales with pool size (23.0 ns per pool record for R1+R2+R3
combined). R4 queries the pool against the S1 matrix, so its per-query cost scales with
S1 size and it runs over every pool record.

| split/country | S1 | pool | forward queries | R1-R3 | R4 | total |
|---|---|---|---|---|---|---|
| test/france | 259,452 | 1,434,993 | 259,452 | 2.38 h | 0.24 h | **2.65 h** (measured) |
| train/india | 883,188 | 4,133,346 | 248,132 | 6.55 h | 2.38 h | 8.93 h |
| train/us | 1,323,633 | 6,186,873 | 371,872 | 14.70 h | 5.35 h | 20.05 h |
| test/india | 809,986 | 4,717,565 | 809,986 | 24.42 h | 2.50 h | 26.92 h |
| test/us | 663,106 | 3,817,031 | 663,106 | 16.17 h | 1.65 h | 17.82 h |
| **total** | | | | | | **76.37 h** |

Only the france row is measured. The other four are projected under a linear-in-pool
model fitted to that single row, which is the weakest part of this document: the model
is untested above a 1.4 M pool, and it is the term that multiplies out to 74 of the
76 hours. Validating it against train/us (the largest pool) is the next measurement.

Test alone is 47.4 h of the 76.4 h. Train alone is 29.0 h, and the train search exists
only to supply the recall gates (val ground truth) and a Phase B training set; Phase B
is explicitly out of scope for Phase A.

## Parameters not yet explored

Each of these is a recorded parameter change of the kind the plan pre-authorises
("reduce `k_*` or raise `min_df` (or add `max_df`) and record the change"), and each is
cheap to measure. None has been measured yet, so none is claimed as a saving:

1. **Batch amortisation.** All numbers above come from 200-query batches. If per-query
   cost falls with batch size, every projection is proportionally pessimistic.
2. **`sp_matmul_topn` threshold.** The search currently passes no similarity threshold,
   so the kernel builds and ranks pairs that no downstream rule could ever accept. A
   threshold prunes them inside the kernel.
3. **Smaller `k_*`.** `k_name`/`k_addr`/`k_comb` are 50; `k_total` is 100, so the
   forward retrievers are already retrieving more than the cap keeps.

## Gate decision

G2.5 is not met, and under gate discipline no full run starts until it is. The
parameter work above continues, since it does not depend on any decision from outside.
If it does not bring the projection inside the available wall-clock, this becomes a
scope question rather than a tuning one — reducing what gets searched (train's 400,000
fit-sample, or R4's coverage) trades measured recall for hours, and that trade is not
mine to make silently.
