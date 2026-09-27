# Stage 3 pair classifier (train val, out-of-sample half)

Countries: india. 25,000 entities, 2,417,855 candidate pairs, candidate recall 0.9199.
Model: HistGradientBoosting, 274 iterations, 50 features. Fit on half A, decision tuned and scored on half B.

All-empty baseline (half B): 0.0543

| rule | t1 | t2 | alpha | macro F0.5 |
| --- | --- | --- | --- | --- |
| D3 | 0.700 | 0.100 | 0.70 | 0.9490 |
| D2 | 0.700 | 0.100 | 0.70 | 0.9489 |
| D1 | 0.700 | - | - | 0.9488 |

Best: **D3** at macro F0.5 **0.9490** (pair precision 0.988, recall 0.890).

Top features (permutation AUC drop):

- a_unm_n_b: 0.0008
- sk_ratio: 0.0005
- a_idf_jacc: 0.0005
- name_partial: 0.0003
- unm_idf_b: 0.0003
- freq_b: 0.0003
- len_b: 0.0003
- cos_name: 0.0001
- num_conflict: 0.0001
- sk_partial: 0.0001
- freq_a: 0.0001
- rank_r2: 0.0001
