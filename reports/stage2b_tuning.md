# Stage 2b tuning (train val)

Tuned over 25,000 searched val entities carrying 86,680 true links.
All-empty baseline (the singleton share): **0.0546**

Best per score x rule:

| score | rule | t1 | t2 | alpha | macro F0.5 |
| --- | --- | --- | --- | --- | --- |
| S_A | D3 | 0.450 | 0.450 | 0.80 | 0.6031 |
| S_B | D3 | 0.825 | 0.825 | 0.90 | 0.5787 |
| S_A | D1 | 0.825 | - | - | 0.4714 |
| S_A | D2 | 0.825 | 0.825 | 0.80 | 0.4714 |
| S_B | D2 | 0.925 | 0.875 | 0.80 | 0.4514 |
| S_B | D1 | 0.875 | - | - | 0.4512 |

Overall best: **S_A / D3** at macro F0.5 **0.6031**.
