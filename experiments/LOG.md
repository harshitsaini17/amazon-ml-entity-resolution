# Experiment log

Metric: out-of-sample macro F0.5, India val half B (12,5xx entities), `experiments/harness.py`.

## Baseline

| seed | F0.5 | AUC |
| --- | --- | --- |
| 42 | 0.91171 | 0.99941 |
| 1 | 0.91184 | 0.99941 |
| 2 | 0.91195 | 0.99940 |

Seed spread is 0.00024. Noise floor (rule 3) is max(0.002, 2 × 0.00024) = **0.002**.
Incumbent: 0.9117.

## Error anatomy (baseline, half B)

| bucket | pairs | note |
| --- | --- | --- |
| true positives | 36,391 | 14.5% have a non-Latin candidate name |
| wrong merges (FP) | 1,126 | **40%** have a non-Latin candidate name; median score 0.85 |
| decision misses (FN, scored) | 3,587 | **41%** non-Latin; score spread flat from 0 to 0.7 |
| retrieval misses | 3,460 | not in candidates at all |

- 24% of India S2 names and 13% of India S3 names are in an Indic script. S1 is always
  Latin.
- Every string feature (rapidfuzz on `name_norm`) compares Latin to Devanagari, so it
  says nothing for those pairs. The model can only lean on address and retrieval rank.
- That explains why non-Latin pairs are about 3× over-represented in both FP and FN.

---

## H1: transliterated name features

- **Hypothesis:** add name similarity computed on a script-independent consonant
  skeleton (`src/translit.py`: 9 Indic scripts mapped to Latin via the shared ISCII
  layout, then consonants only).
- **Targets:** FP and FN on non-Latin pairs.
- **Prediction:** +0.005 or more. The non-Latin share of errors should drop toward the
  14.5% base rate.
- **Refuted if:** the gain is under 0.002.

**Result:** seed 42 scored 0.93392 and seed 1 scored 0.93404, with AUC 0.99975. That is
**+0.0222** over the incumbent, about 11× the noise floor.
**Decision: ADOPTED.** New incumbent: 0.9339.

### Anatomy after H1 (t1=0.725)
FP 1,126 → 703, FN 3,587 → 2,253, TP 36,391 → 37,725.

- The remaining top FPs have near-identical names but address **numbers** that
  disagree: `b 129` vs `c 129`, `20 b` vs `31 b`, `1 58 7` vs `10 58 7`,
  `2 63a` vs `2 68a`. `digits_jacc` is a single set Jaccard over every digit group,
  which is too coarse to catch a single conflicting number.
- Some FN addresses are still in native script (`उत्तर प्रदेश`, `ಕರ್ನಾಟಕ`), so the
  address string features have the same script gap the names had.

## H2: address-number agreement and a transliterated address

- **Hypothesis:** add the following, targeting FP (a conflicting number is evidence of
  a different business):
  - number tokens on each side (digit-bearing tokens such as `129`, `4a`, `68a`), with
    the count that match, the count that conflict, and an overlap coefficient;
  - whether the first number matches;
  - token-set similarity on the address skeleton (skeleton = the H1 consonant form),
    which also closes the address script gap.
- **Prediction:** +0.002 or more, mostly from FP.
- **Refuted if:** the gain is under 0.002.

**Result:** seed 42 scored 0.93845 and seed 1 scored 0.93891. That is **+0.0046** over
H1, 2.3× the noise floor.
**Decision: ADOPTED.** New incumbent: 0.9385.

## H3: expected-F0.5 decision instead of thresholds

- **Hypothesis:** the D1/D2/D3 rules are global thresholds. The metric, though, is F0.5
  per entity, and the best set to predict depends on that entity's whole score
  profile. With calibrated probabilities, choose for each S1 the top-k that maximizes
  expected F0.5 ≈ 1.25·Σp_sel / (0.25·T̂ + k), where T̂ = Σp + c.
  - k = 0 scores P(no match) = Π(1 − p).
  - c accounts for true matches retrieval missed, and is tuned on the grid.
  - The one-owner step (D3) is kept first.
- **Targets:** FN on multi-match entities and FP on weak singletons.
- **Prediction:** +0.002 or more.
- **Refuted if:** the gain is under 0.002.

**Result:** seed 42 scored 0.93780, which is −0.0007 against H2's 0.93845. The best
setting was temperature 1.0 with c = 0, i.e. the raw probabilities, and it still lost to
the threshold rules. The GBM probabilities are close to calibrated, but the
independence assumption behind the expected F0.5 (true matches of one S1 are
correlated) costs more than the per-entity flexibility gains.
**Decision: REFUTED, reverted.** Decision layer, no-effect streak 1/3.

## H4: more model capacity

- **Hypothesis:** with 45 features and 1.2M training pairs, a bigger model (127 leaves,
  lr 0.05, min_samples_leaf 20) finds interactions the default misses (for example
  script_mix × address agreement).
- **Targets:** all buckets.
- **Prediction:** +0.002 or more.
- **Cost:** about 2–3× the fit time, test-time scoring only (rule 6 applies).

**Result:** seed 42 scored 0.93880, +0.0003 over H2. That is within the noise floor.
**Decision: NO EFFECT, reverted** (it would also add about 1.5× to fit cost). Model
layer, streak 1/3.

## H5: rarity-weighted name token agreement

- **Observation:** after H2, the top FPs share a common word (a city, or a generic word
  like `marketing` or `pvt`) but differ in one rare, distinctive word:
  `jaipur media / jaipur grenden`, `pune city estate / pune city food`,
  `kaloor medical / kaloor management`, `big finance / big business`. Token-set ratios
  reward the overlap and don't penalize the rare conflict.
- **Hypothesis:** add these features, computed on skeleton tokens so they work across
  scripts:
  - IDF-weighted token Jaccard (IDF counted over the candidate entities);
  - the maximum IDF of an *unmatched* token on each side;
  - the count of unmatched tokens on each side.
  Tokens are fuzzily matched (ratio ≥ 80), so typos still count as agreement.
- **Targets:** FP.
- **Prediction:** +0.002 or more.

**Result:** seed 42 scored 0.94669 and seed 1 scored 0.94674, with AUC 0.99989. That is
**+0.0082** over H2, 4× the noise floor.
**Decision: ADOPTED.** New incumbent: 0.9467. The IDF is unsupervised (document
frequency over the entities being compared), so it recomputes on test with no labels.

## H6: rarity-weighted address token agreement

- **Hypothesis:** the H5 trick applied to address skeleton tokens. Address FPs share
  city and state words (`jaipur`, `rajasthan`, `mumbai`), which token-set ratios treat
  the same as a street or building name. IDF weighting separates the two.
- **Targets:** FP.
- **Prediction:** +0.002 or more.

**Result:** seed 42 scored 0.94901 and seed 1 scored 0.94875. That is **+0.0022** over
H5 on average, just above the 0.002 floor, and both seeds individually clear it.
**Decision: ADOPTED (marginal).** New incumbent: **0.9489**.

## Summary so far

| # | hypothesis | layer | Δ F0.5 | decision |
| --- | --- | --- | --- | --- |
| H1 | transliterated name skeleton | features | +0.0222 | adopted |
| H2 | address number agreement + address skeleton | features | +0.0046 | adopted |
| H3 | expected-F0.5 per-entity decision | decision | −0.0007 | refuted |
| H4 | bigger GBM | model | +0.0003 | no effect |
| H5 | IDF-weighted name tokens | features | +0.0082 | adopted |
| H6 | IDF-weighted address tokens | features | +0.0022 | adopted |

Total: 0.9117 → 0.9489 (**+0.0372**) on out-of-sample India val.

## Promotion (rule 9)

H1+H2+H5+H6 moved into `src/stage3_model.py` (55 features) and `src/translit.py`.
The real `--stage 3 --split train` was rerun and `--evaluate --layers L3,L4` reports:

| measure | harness (H6) | real pipeline |
| --- | --- | --- |
| macro F0.5, val half B | 0.9489 | **0.9496** |
| ROC AUC | — | 0.9999 |
| wrong merges / decision misses / retrieval misses | — | 504 / 1,209 / 3,460 |

The two agree within the 0.002 noise floor, so the promotion is verified. That is
**+0.0379** over the 0.9117 baseline. It clears rule 10's merge bar.

Promoting needed three engineering fixes, none of which changes a feature value:

- **IDF matching.** Token-pair scores are cached, and the fallback weight is computed
  per country. That took features from 17.1 s to 3.9 s per 50k pairs.
- **Derivation.** It runs across spawn workers; fork deadlocked in Polars.
- **Memory.** IDF counts are streamed over all records, and full text columns are
  derived only for paired entities. The first attempt held about 12 GB, and the machine
  killed it at 16 GB. The fixed run peaked at 7.9 GB.

The remaining error is now mostly retrieval: 3,460 true matches are never retrieved. The
next bucket to work on is Stage 2 recall.
