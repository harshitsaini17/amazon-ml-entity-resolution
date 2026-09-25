# BLOCKERS

## G2.5 (Stage 2 runtime) — FAILS, no full run started

**Written 26 Sep 04:20 IST.** Time-box 26 Sep 14:00 IST (~9.7 h). Deadline 27 Sep
23:59 IST (~44 h).

Full detail and every measurement: `reports/stage2_projection.md`.

### The number

A full Stage 2 search over test + train projects **~41 h at `max_df=0.1`** and
**~120 h unpruned**, with forward at 1 thread and reverse at 12 (the fastest measured
threading). Nothing fits the time-box, and only the damaging configuration fits the
deadline at all.

### Why tuning cannot fix it

Four of the five knobs are now measured and empty:

| knob | result |
|---|---|
| `threads` | already spent — 1.7× forward, and reverse takes the opposite value |
| `k_*` | **flat** (16.65–16.87 ms/q across k=50/20/10/5) — cost is the product, not top-k |
| similarity threshold | **flat** — prunes the output, not the work |
| batch size | **flat** — so the 200-query calibration was sound |
| `max_df` | the only large knob, and it is the one that breaks retrieval |

`max_df=0.1` changes the best hit for **62 % of name queries and 64 % of address
queries**. This corrects the previous version of the projection report, which called it
nearly free on the strength of hit *counts*; counts stay at k while contents change.

### What is left, all of it a trade I should not make alone

1. **Drop R3 (combined retriever): −17.2 h.** 50.5 % of forward cost. R1+R2 already
   retrieve 50 each into a `k_total=100` cap, so R3's marginal contribution may be
   small — unmeasured, but measurable against train val ground truth rather than a proxy.
2. **Train val only, dropping the approved 400,000 fit sample: −8.7 h.** The sample
   feeds Phase B, which is out of Phase A scope. Val alone keeps G2.1–G2.3 intact.
3. **Blocking / inverted index: potentially an order of magnitude.** Every query
   currently scores all 4.7 M pool records of its country. Architecture change, not
   tuning, and its recall cost is unbounded by anything measured here.

1 + 2 together reach **~16 h at `max_df=0.1`** or **~50 h unpruned** — the first still
outside the time-box, the second outside the deadline.

### Status

Stopped here, per gate discipline. Stage 2 code is complete and tested (241 pass);
Tasks 12–15 are unblocked the moment the scope question is answered. Awaiting a decision
on which recall-for-hours trade to take.
