# ML Challenge 2026: Business Entity Resolution Solution

**Team Name:** [Your Team Name]
**Team Members:** [List all team members]
**Submission Date:** [Date]

---

## 1. Executive Summary

Three retrieval passes run inside each country: TF-IDF over names (R1), over addresses
(R2), and a reverse pool-to-S1 pass (R4). Their merged candidates go to a
gradient-boosted pair classifier over 55 string, number, transliteration and
token-rarity features. A tuned
per-S1 decision rule keeps a match only when the classifier is confident *and* the match
clearly beats its rivals, which trades recall for the precision F0.5 rewards. Out of
sample on India validation, macro F0.5 is **0.9496** against 0.9687 for a perfect
decision over the same candidates.

---

## 2. Methodology

### 2.1 Problem Analysis

- **Country is a hard block.** 7,638,365 of 7,638,365 labeled train pairs (100.0000%)
  share a normalized country, so no recall is lost by searching one country at a time.
  Measured by layer L1 of `src/evaluate_layers.py`.
- **Test contains a country train does not (France).** Nothing in the pipeline lists
  countries. Normalization, vocabulary and search are all fitted per country from the
  data, and the model features are country-free.
- **The noise is character-level.** Examples: case (`BOMBAY ENGINEERING`), OCR-style
  digit swaps (`Techn0logies`, `Agr0`), dropped or added legal suffixes (`Pvt Ltd` vs
  `Private` vs nothing), junk tokens (`(ID: 41266)`, `[Limited]`), and records in another
  script (Devanagari, Kannada, Malayalam).
- **Most S1 have matches.** On India val only 5.4% are singletons, so predicting nothing
  scores 0.054. Recall matters, but a wrong merge still costs more than a miss.

### 2.2 Solution Strategy

**Approach Type:** Blocking + retrieval + classifier + tuned decision rule.
**Core Innovation:** Every stage has a measured invariant and a gate. Train and test
settings are proven identical by hash, and each layer's losses are measured separately
(Section 5), so tuning goes where the loss actually is.

---

## 3. Candidate Generation (Blocking)

- **Blocking keys used:** the normalized country (hard block). Inside a country:
  - R1: word TF-IDF on the normalized name.
  - R2: word TF-IDF on the normalized address.
  - R4: reverse search, pool record to top-5 S1.
  - All three use sparse top-k cosine (`sparse_dot_topn`).
  - A combined name+address retriever (R3) exists but is disabled. It doubles forward
    cost for +0.036 recall.
- **Merging:** union of retrievers, ranked by best rank across retrievers, capped at
  K_total=100 per S1 (hard cap 150).
- **Candidate pairs generated (test):** 12,387,070 for France (47.7 per S1). India and
  US: see the README status section.
- **How true matches were not lost:**
  - Per-retriever and union recall are measured on held-out labeled entities (layer L2).
  - The cap's cost is measured separately (layer L2m).
  - India val union recall is 0.9199 over 86,680 true pairs, and the cap costs 0.0000
    of it.
  - Retrieval misses are dumped with raw text to `reports/layers/debug/`. Most are
    cross-script names (Latin vs Devanagari) and single-token typos that word tokens
    cannot bridge.

---

## 4. Matching Model

**Features used (35):**
- Retrieval: `cos_name`, `cos_addr`, `cos_comb`, per-retriever ranks, reverse hit and
  rank, `final_rank`, candidate count. Rivalry features: gap to the top cosine, rank
  within the S1, gap to the pool record's best S1, number of rivals.
- Name: rapidfuzz token-set, ratio and partial ratio on the full and the core
  (legal-suffix-stripped) name, and legal-form equality.
- Address: token-set, token-sort and partial ratio. Postcode and house-number equality
  (and whether both are present), Jaccard of digit groups, numeral equality, and the
  address quality tier on both sides.
- Other: name frequency on both sides (common names are weaker evidence), lengths, and
  candidate source (S2/S3).

**Model type:** scikit-learn `HistGradientBoostingClassifier` (BSD-3), 521 iterations.
No pretrained model.
**Threshold selection method:**
1. Split searched val entities in half by md5.
2. Fit on half A.
3. Grid-search three decision rules on half B for macro F0.5. D1 is a global threshold.
   D2/D3 keep the top match at t1 and further matches within alpha of the top at t2.
4. Refit the model on all of val with the chosen rule. Winner: D3, t1=0.575, t2=0.1,
   alpha=0.7.

---

## 5. Results & Error Analysis

Measured on India val half B, which the model was not fitted on (`reports/layers/`):

| layer | measure | value |
| --- | --- | --- |
| L1 country block | true pairs within one country | 100.0000% |
| L2 retrieval | union recall (R1 0.397, R2 0.861) | 0.9199 |
| L2m merge | cap loss / oracle macro F0.5 | 0.0000 / 0.9687 |
| L3 model | ROC AUC / average precision | 0.9999 / 0.9979 |
| L4 decision | **macro F0.5** (pair P 0.987, R 0.893) | **0.9496** |

- **F_0.5 Score (macro):** 0.9496 on validation.
- **Where the 0.019 gap to the oracle goes:**

  | error type | pairs |
  | --- | --- |
  | wrong merges | 504 |
  | matches scored but rejected | 1,209 |
  | matches never retrieved | 3,460 |

- **Common false positives (wrong merges):** exact or near-exact name duplicates that
  are different businesses by label. Examples: `Bombay Engineering Private Limited` vs
  `BOMBAY ENGINEERING PRIVATE LIMITED`, or `Godbless Traders Pvt Ltd` vs
  `Godbless Traders Overseas Pvt`. The classifier cannot tell these apart from the name;
  the address is the only signal.
- **Common false negatives (missed matches):** records in another script
  (`Shree Energy Pvt Ltd` vs its Malayalam form) and digit/letter swaps
  (`Trifecta Techn0logies`). Also truncated legal forms that fall just under t1
  (scores around 0.70).
- **What fixed most of them:** the analysis above drove four adopted hypotheses, listed
  in `experiments/LOG.md`:
  - Indic-to-Latin transliteration with a consonant skeleton, which fixes cross-script
    pairs.
  - Address number agreement, so a conflicting house number rejects a name duplicate.
  - IDF-weighted name tokens.
  - IDF-weighted address tokens, so one rare conflicting word outweighs shared city
    words.

  Together they cut wrong merges from 1,126 to 504 and decision misses from 3,587 to
  1,209.

---

## 6. Conclusion

Per-country TF-IDF retrieval with a reverse pass reaches 0.92 recall. A GBM over string
and rivalry features with an F0.5-tuned rule reaches 0.91 macro F0.5 out of sample.
The next gains are in transliteration (non-Latin names) and in digit/letter-swap
normalization. Those account for both the retrieval misses and most of the decision
misses.

---

## Appendix

### A. Code Artefacts

`code/business_entity_resolution/`:

- `src/run.py`: single CLI.
- `src/stage0_ingest.py`: TSV to Parquet, ground-truth tables, val split.
- `src/stage1_normalize.py`: name, address and country normalization.
- `src/stage2_search.py` / `stage2_merge.py`: retrieval and merge. Writes
  `candidate_pairs.tsv`.
- `src/stage2b_baseline.py`: rule baseline.
- `src/stage3_model.py`: classifier and decision. Writes `matching_results.tsv`.
- `src/evaluate_layers.py`: per-layer evaluation.
- `src/verify/`: gates.
- `configs/default.yaml`: every tunable.
- `scripts/pipeline.sh`: end to end.

Reproduce with `scripts/pipeline.sh setup && scripts/pipeline.sh all`. The README gives
per-step commands and how to split the search across machines.

### B. Additional Results

- `reports/layers/layer_gates.md`: every layer check.
- `reports/layers/layer_metrics.json`: per-country recall, recall@k, calibration.
- `reports/stage3_model.md`: decision grid and feature importance.
