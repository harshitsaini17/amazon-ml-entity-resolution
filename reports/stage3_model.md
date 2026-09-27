# Stage 3 pair classifier (train val, out-of-sample half)

Countries: india. 25,000 entities, 2,417,855 candidate pairs, candidate recall 0.9199.
Model: HistGradientBoosting, 293 iterations, 55 features. Fit on half A, decision tuned and scored on half B.

All-empty baseline (half B): 0.0543

| rule | t1 | t2 | alpha | macro F0.5 |
| --- | --- | --- | --- | --- |
| D3 | 0.725 | 0.675 | 0.50 | 0.9496 |
| D2 | 0.725 | 0.675 | 0.50 | 0.9495 |
| D1 | 0.675 | - | - | 0.9494 |

Best: **D3** at macro F0.5 **0.9496** (pair precision 0.987, recall 0.893).

Top features (permutation AUC drop):

- a_unm_n_b: 0.0007
- sk_ratio: 0.0006
- unm_idf_b: 0.0003
- name_partial: 0.0003
- a_idf_jacc: 0.0002
- len_b: 0.0002
- freq_b: 0.0002
- cos_name: 0.0001
- cos_gap_owner: 0.0001
- num_conflict: 0.0001
- a_unm_idf_b: 0.0001
- sk_partial: 0.0001
