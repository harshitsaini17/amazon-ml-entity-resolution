# Stage 2 runtime projection (gate G2.5)

**Status: G2.5 FAILS, by a wide margin.** A full Stage 2 search projects **~299 h**
unpruned. The most aggressive scope cut measured (train val only, R3 dropped) still
projects **~113 h**. The time-box is 26 Sep 14:00 IST (~9.5 h from writing) and the
deadline is 27 Sep 23:59 IST (~43 h). Nothing measured fits either.

**The conclusion does not depend on the cost model.** The first version of this document
used a linear-in-pool model and got 120 h unpruned; the refit below gets 299 h. Both
exceed the deadline, so the scope question stands whichever is right.

No full run has been started. See `reports/BLOCKERS.md`.

## Correction 1: `max_df=0.1` is not free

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

## Correction 2: the linear-in-pool model was wrong, and optimistic

The previous version projected four of five groups linear in pool size from a single
measured group (test/france), and flagged that as its weakest claim:

> the model is untested above a 1.4 M pool, and it is the term that multiplies out to 74
> of the 76 hours.

It is now tested, on train/india (4.13 M pool, 2.88× france). It does not hold:

| retriever | france ms/q | india ms/q | linear prediction | fitted exponent |
|---|---|---|---|---|
| R1 name | 5.635 | 13.83 | 16.2 | **0.85** (sublinear) |
| R2 addr | 28.708 | **190.19** | 82.7 | **1.79** (near-quadratic) |
| R3 comb | ~34 (est) | 206.41 | — | R1+R2 (204.02 measured) |

**Address cost scales as pool^1.79.** Name is mildly sublinear, so names are fine; the
whole runtime problem is one retriever. The mechanism: cost is driven by how many pool
records share an n-gram with the query, and india's addresses repeat far more than
france's, so each `char_wb` 3-gram touches proportionally more of a larger pool. Density
compounds with size instead of staying fixed.

R3 measuring 206.41 against R1+R2's 204.02 also confirms the `hstack` additivity the
combined retriever assumes, which is why R3 is estimated as R1+R2 below rather than
measured per group.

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

## What R3 actually buys, measured against ground truth

`scripts/probe_r3.py` on train/india val, 1,500 sampled queries, 5,153 truth links, all
of them reachable in this country's pool (so no reachability ceiling distorts this):

| retrieved by | recall_macro | recall_micro |
|---|---|---|
| R1 (name) | 0.3917 | 0.3938 |
| R2 (addr) | 0.8187 | 0.8166 |
| R3 (comb) | 0.7399 | 0.7440 |
| R1+R2 | 0.8953 | 0.8921 |
| **R1+R2+R3** | **0.9290** | **0.9276** |

R3 contributes **183 of 5,153 true links that R1 and R2 both miss (+0.0355 recall)**, 143
of them at rank ≤ `keep_top_per_retriever`, so protected from the cap. It helps on 11.0 %
of queries. For that it costs **50.3 % of forward runtime.**

So R3 is neither free nor worthless: dropping it halves Stage 2 and costs ~3.6 points of
candidate recall, which propagates to every downstream F0.5 number. This is real recall
against labels, not the `overlap@k` proxy used for `max_df`.

Note also **address carries the recall** (0.817 alone vs name's 0.394) while being the
retriever that scales near-quadratically. The expensive component and the valuable
component are the same one, so there is no cheap trade hiding here.

## Projection, refit, unpruned

Forward = 2 × (name + addr), using the fitted exponents. Train rows show both the full
approved query set (val + 400,000 fit sample) and val only.

| split/country | pool | fwd ms/q | full | val only | val, no R3 |
|---|---|---|---|---|---|
| test/france | 1,434,993 | 68.7 | 5.0 h | 5.0 h | 2.5 h |
| test/india | 4,717,565 | 512.7 | 115.4 h | 115.4 h | 57.7 h |
| test/us | 3,817,031 | 355.8 | 65.5 h | 65.5 h | 32.8 h |
| train/india | 4,133,346 | 408.0 | 28.1 h | 10.0 h | 5.0 h |
| train/us | 6,186,873 | 821.1 | 84.8 h | 30.1 h | 15.1 h |
| **total** | | | **298.8 h** | **225.9 h** | **113.0 h** |

Test is unavoidable — it is the submission. Test alone is 185.9 h, or 93.0 h without R3.

The exponents are fitted from two points, so treat the magnitude as indicative and the
direction as established: super-linear address scaling is measured, not assumed, and
train/us (6.2 M pool, the largest) is the least constrained cell in the table.

## What is left

Ranked by hours removed. Every one of these trades measured recall or requires new code;
none is free, which is the whole reason this document ends in a question.

1. **Blocking or an inverted index: potentially an order of magnitude.** Every query
   currently scores against all 4.7 M pool records of its country, and the near-quadratic
   address scaling is a direct consequence. Restricting each query to pool records
   sharing a rare n-gram (or a postcode / house-number key) attacks the actual mechanism
   rather than trimming constants. This is the only option that plausibly closes a
   100 h+ gap. It is new code with its own recall gate, and the recall cost is bounded by
   nothing measured so far.
2. **A cheaper address representation.** `char_wb` 3-grams on addresses generate the
   density that costs 190 ms/query. A word-level analyzer, or a longer n-gram, cuts
   nnz/row by a large factor. This is a config change measurable in minutes — but it
   changes the field that carries most of the recall, so it needs the val gate to justify
   it.
3. **Drop R3: −50 %,** at −0.0355 recall_micro (measured above).
4. **Train val only, dropping the approved 400,000 fit sample: −73 h.** The sample feeds
   Phase B, which is out of Phase A scope; val alone keeps G2.1–G2.3 intact.
5. **`max_df=0.3`: −20 % or so,** the only pruning level that survived the agreement
   check (name overlap 1.000, addr 0.962/0.767 top-1).

3 + 4 + 5 together reach roughly **90 h**, still twice the deadline. Only option 1 or 2
changes the order of magnitude.

## Gate decision

G2.5 is not met and under gate discipline no full run starts. The tuning space is
measured and exhausted: `k`, similarity threshold and batch size are flat, threads is
already spent, `max_df` damages retrieval, and the cost is concentrated in the one
retriever that also carries the recall. What remains is an architecture change (blocking)
or a representation change for addresses, either of which needs its own recall gate, plus
scope cuts whose recall cost is now quantified. Every remaining option trades measured
recall or adds unvalidated code, so the choice is not mine to make silently.
