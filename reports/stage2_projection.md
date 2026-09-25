# Stage 2 runtime projection (gate G2.5)

**Status: G2.5 FAILS.** No setting measured brings a full Stage 2 search inside the
26 Sep 14:00 IST time-box (~9.7 h remaining when this was written). The fastest
*correct* configuration projects **~120 h**. The fastest configuration of any kind
projects **~41 h**, and it gets there by degrading retrieval badly enough that it
should not be adopted without a decision from outside this document.

No full run has been started. See `reports/BLOCKERS.md`.

## Correction to the previous version of this document

The previous version claimed `max_df=0.1` was nearly free:

> Removing them changes what the kernel does, not meaningfully what it scores.

**That claim was wrong, and it was wrong because of how I measured it.** The evidence
offered was that every retriever still returned a full 10,000 hits (200 queries × k=50).
That only shows pruning returns *k* hits; it does not show it returns *the same* hits.
Pruning can keep the count and change the contents, and that is exactly what it does.

`scripts/probe_prune.py` measures agreement with the unpruned ranking instead of hit
counts. Test has no labels, so this is a proxy, not recall — but the unpruned top-k is
what the committed config would have retrieved, so agreement with it is the fraction of
the intended behaviour pruning preserves. Measured on test/france, threads=1, k=50:

| `max_df` | name overlap@k | name top1 | name ms/q | addr overlap@k | addr top1 | addr ms/q |
|---|---|---|---|---|---|---|
| 1.0 | 1.000 | 1.000 | 5.635 | 1.000 | 1.000 | 28.708 |
| 0.3 | 1.000 | 1.000 | 5.435 | 0.962 | 0.767 | 22.006 |
| 0.1 | 0.859 | **0.380** | 3.371 | 0.642 | **0.360** | 5.525 |
| 0.05 | 0.729 | 0.240 | 2.318 | 0.498 | 0.277 | 3.136 |
| 0.01 | 0.273 | 0.053 | 0.291 | 0.370 | 0.130 | 0.575 |

At `max_df=0.1` the **best hit changes for 62 % of name queries and 64 % of address
queries.** That is not a cheap speedup, it is a different retriever. The mechanism I
described was real — a few dozen near-zero-IDF n-grams do carry much of the kernel cost —
but "near-zero IDF" is not "zero contribution", and with `sublinear_tf` those fragments
still break ties between otherwise similar addresses.

The single-field grid also hid a genuinely cheap setting. **`max_df=0.3` is close to
free for name** (vocabulary unchanged, overlap 1.000) and costs address 7 terms out of
12,051 for a 23 % speedup at 0.962 overlap. It is the only pruning level measured that a
recall gate might survive — but as the projection below shows, it does not save enough
hours to matter.

## Threads: a free 1.7× forward, and the reverse direction wants the opposite

`sp_matmul_topn` is memory-bandwidth bound, not compute bound. Measured on identical
matrices in one process (test/france, k=50):

| threads | forward ms/query |
|---|---|
| 1 | 9.676 |
| 2 | 9.588 |
| 6 | 14.609 |
| 12 | 16.658 |

Monotonic the wrong way. The 12-thread point reproduces three earlier independent
measurements (16.66 / 16.71 / 16.39 / 16.05), so it is real rather than drift. Each
thread carries its own accumulator over the whole pool (~5.7 MB for france), so 12 of
them thrash L3 where 1 stays near cache. I had earlier read `842 % CPU` as evidence
threading was working; it was eight cores busy making the search slower.

**The reverse retriever inverts this.** R4 measured 0.61 ms/query at 12 threads and
1.63 ms/query at 1 — the opposite direction from R2's 10.47 → 5.22 over the same change.
This is the bandwidth story rather than an exception to it: a forward query accumulates
over the pool (1.4 M records), a reverse query over the S1 matrix (259 k), which is small
enough that private accumulators stay near cache and the spare cores come free. A single
global `threads` is wrong for one direction whichever way it is set, so
`configs/default.yaml` now carries `threads: 1` and `threads_reverse: 12`.

## Two knobs that do nothing, so they cannot be spent

Both were listed as unexplored savings in the previous version. Both are now measured and
neither is a lever:

- **`k` is flat.** 16.650 / 16.739 / 16.866 / 16.702 ms/query at k = 50 / 20 / 10 / 5.
  The cost is the sparse product over the whole pool, not the top-k selection. This kills
  the plan's pre-authorised "reduce `k_*`" option: it buys nothing.
- **A similarity threshold is flat.** Hits fall exactly as they should (threshold 0.3
  keeps 99.9 % of k×n, 0.5 keeps 51.5 %, 0.9 keeps 5.0 %) while timing never moves
  (16.69 / 16.64 / 17.32 vs 16.66 unthresholded). It prunes the *output*, not the work.
  It would cost recall and buy zero hours.
- **Batch size is flat** (16.39 / 16.47 / 16.48 / 16.26 ms/query at n = 200 / 1 k / 5 k /
  10 k), which retires my own worry that the 200-query calibration was pessimistic
  against a 100,000-row production chunk. It was not; the projections stand.

## Projection, `max_df=0.1`, forward at 1 thread and reverse at 12

Forward cost per query scales with pool size (**12.22 ns per pool record** for R1+R2+R3
combined). Reverse queries the pool against the S1 matrix, so its per-query cost scales
with S1 size (**2.35 ns per S1 record**) and it runs over every pool record. Train query
counts are val plus the approved 400,000 fit sample, apportioned by country.

| split/country | queries | forward ms/q | forward h | reverse h | total |
|---|---|---|---|---|---|
| test/france | 259,452 | 17.53 | 1.26 | 0.24 | **1.51** (measured) |
| test/india | 809,986 | 57.63 | 12.97 | 2.50 | 15.46 |
| test/us | 663,106 | 46.63 | 8.59 | 1.65 | 10.24 |
| train/india | 248,060 | 50.49 | 3.48 | 0.67 | 4.15 |
| train/us | 371,944 | 75.58 | 7.81 | 1.50 | 9.31 |
| **total** | | | **34.11** | **6.56** | **40.67 h** |

Test alone is 22.82 h; train alone is 17.85 h.

**The same table without the damaging pruning is ~120 h** (forward ~114 h): the
`max_df=1.0` field costs are 5.635 and 28.708 ms/q against 3.371 and 5.525 at 0.1.
`max_df=0.3`, the only pruning level that survives the agreement check, lands near
**~107 h** — it is measured per field but R3's combined cost at 0.3 is estimated by
addition (name+addr nnz adds under `hstack`, which held at 0.1: 3.371+5.525=8.90 vs R3's
measured 8.85), not measured directly.

Only the france row is measured end to end. The other four are projected linear in pool
size from that single row. This remains the weakest part of the document — the model is
untested above a 1.4 M pool and it multiplies out to 39 of the 41 hours.

## What is left, and what it costs

Ranked by hours saved, with what each one gives up:

1. **Drop R3 (combined retriever): −17.2 h forward.** R3 is 50.5 % of forward cost
   (8.85 of 17.53 ms/q). R1 and R2 already retrieve 50 each and the merge caps at
   `k_total=100` of 150, so R3's marginal contribution after capping may be small — but
   "may be" is the problem: this is measurable against train val ground truth and has not
   been measured. Unlike `max_df`, it can be settled with real recall rather than a proxy.
2. **Train val only, dropping the 400,000 fit sample: −8.7 h** (train 17.85 → 4.77 h).
   The fit sample exists to supply a Phase B training set; Phase B is explicitly out of
   Phase A scope. The recall gates need only val, which keeps G2.1–G2.3 intact.
3. **Blocking / inverted index: potentially an order of magnitude.** Every forward query
   currently scores against all 4.7 M pool records of its country. This is an
   architecture change, not tuning, and it trades recall for time in a way no
   measurement here bounds.

Options 1 and 2 together bring test + train val to roughly **16 h at `max_df=0.1`**, or
roughly **50 h unpruned** — still outside the time-box either way.

## Gate decision

G2.5 is not met and under gate discipline no full run starts. The tuning space is now
measured rather than assumed: `k`, threshold and batch size are empty, threads is already
spent, and `max_df` is the only large knob left — and it is the one that damages
retrieval. What remains are scope reductions (drop a retriever, drop the fit sample) and
an architecture change, all of which trade measured recall for hours. That trade is not
mine to make silently.
