| Gate | Threshold | Measured | Status |
| --- | --- | --- | --- |
| L3 pair classifier ROC AUC (out of sample) | >= 0.95 | AUC=0.9999 AP=0.9979 over 1,207,881 pairs | PASS |
| L4 macro F0.5 (val half B, out of sample) | clearly above predicting nothing | 0.9496 vs all-empty 0.0543; precision=0.987 recall=0.893 | PASS |
| L4 decision gap to oracle | report only | oracle=0.9687 actual=0.9496 gap=0.0191 | PASS |
| L4 error attribution | report only | wrong merges=504, decision misses=1,209, retrieval misses=3,460 | PASS |
