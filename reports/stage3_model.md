# Stage 3 pair classifier (train val, out-of-sample half)

Countries: india. 25,000 entities, 2,417,855 candidate pairs, candidate recall 0.9199.
Model: HistGradientBoosting, 521 iterations, 35 features. Fit on half A, decision tuned and scored on half B.

All-empty baseline (half B): 0.0543

| rule | t1 | t2 | alpha | macro F0.5 |
| --- | --- | --- | --- | --- |
| D3 | 0.575 | 0.100 | 0.70 | 0.9117 |
| D2 | 0.575 | 0.100 | 0.70 | 0.9116 |
| D1 | 0.700 | - | - | 0.9110 |

Best: **D3** at macro F0.5 **0.9117** (pair precision 0.970, recall 0.838).

Top features (permutation AUC drop):

- freq_a: 0.0033
- name_partial: 0.0027
- addr_tsr: 0.0019
- digits_jacc: 0.0017
- len_b: 0.0014
- name_tsr: 0.0011
- rank_r2: 0.0009
- cos_comb: 0.0006
- freq_b: 0.0006
- cos_gap_owner: 0.0005
- cos_addr: 0.0004
- name_ratio: 0.0004
