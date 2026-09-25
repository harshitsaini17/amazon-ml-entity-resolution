# BLOCKERS

## G2.5 (Stage 2 runtime) — FAILS by a wide margin. No full run started.

**Written 26 Sep 04:55 IST.** Time-box 26 Sep 14:00 IST (~9 h). Deadline 27 Sep
23:59 IST (~43 h). Full measurements: `reports/stage2_projection.md`.

### The number

| configuration | projected |
|---|---|
| full, as specified (test + train val + 400k fit sample) | **~299 h** |
| train val only, no fit sample | ~226 h |
| train val only **and** R3 dropped | **~113 h** |
| test alone, R3 dropped (the bare minimum to submit) | ~93 h |

**Nothing measured fits the deadline, let alone the time-box.** The conclusion is robust
to the cost model: the earlier linear-in-pool model gave 120 h and the refit gives 299 h;
both blow the deadline.

### Why this is worse than the earlier estimate

The earlier projection scaled four groups linearly from one measured group and flagged
that as its weakest claim. Measuring train/india (2.88× france's pool) disproved it:

- **R2 address: 28.7 → 190.2 ms/query**, where linear predicted 82.7. Fitted exponent
  **1.79**. Cost scales with how many pool records share an n-gram, and denser address
  vocabularies compound with pool size.
- R1 name: 5.6 → 13.8 ms/query, exponent 0.85. Names are fine.

One retriever is the entire runtime problem, and it is the one carrying the recall.

### Every tuning knob is now measured and spent

| knob | result |
|---|---|
| `threads` | spent: 1.7× forward at 1 thread; reverse wants 12 (both now in config) |
| `k_*` | **flat** across 50/20/10/5 — cost is the sparse product, not top-k |
| similarity threshold | **flat** — prunes output, not work |
| batch size | **flat** — the 200-query calibration was sound |
| `max_df` | 0.1 changes the top hit for 62 % of name / 64 % of address queries |

`max_df=0.3` is the only pruning level that survives an agreement check, worth ~20 %.

### R3's value, measured against ground truth (not a proxy)

train/india val, 1,500 queries, 5,153 truth links, all reachable in-country:

| retrieved by | recall_micro |
|---|---|
| R1 name | 0.394 |
| R2 addr | 0.817 |
| R1+R2 | 0.892 |
| R1+R2+R3 | **0.928** |

R3 costs **50.3 % of forward runtime** and buys **+0.036 recall** (183 links, 143 of them
cap-protected, helping 11 % of queries). Halving runtime costs ~3.6 recall points, which
propagates into every downstream F0.5 number.

### The decision needed

Tuning is exhausted; what remains either trades quantified recall or adds unvalidated
code. In rough order of leverage:

1. **Blocking / inverted index** — the only option that closes a 100 h+ gap, because it
   attacks the super-linear mechanism instead of trimming constants. New code, needs its
   own recall gate, recall cost not yet bounded.
2. **Cheaper address representation** (word-level analyzer or longer n-grams) — minutes to
   measure, but it alters the field carrying most of the recall.
3. **Drop R3** — −50 % for −0.036 recall.
4. **Train val only** — −73 h, and Phase B (which the fit sample serves) is out of scope.
5. **`max_df=0.3`** — roughly −20 %.

Options 3+4+5 together still leave ~90 h.

### Status

Stopped here per gate discipline. Stage 2 code is complete and tested (241 pass);
Tasks 12–15 unblock as soon as the scope question is settled.
