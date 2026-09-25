| Gate | Threshold | Measured | Status |
| --- | --- | --- | --- |
| G1.1 train/source1 | rows out = rows in (exact) | in=2,206,821 out=2,206,821 (diff +0) | PASS |
| G1.1 train/source2 | rows out = rows in (exact) | in=5,034,616 out=5,034,616 (diff +0) | PASS |
| G1.1 train/source3 | rows out = rows in (exact) | in=5,285,603 out=5,285,603 (diff +0) | PASS |
| G1.2 train | below 0.500% | 0.2163% (27,100 names) | PASS |
| G1.4 train | at least 99.9% of true pairs share a country | 100.0000% (0 of 7,638,365 differ) | PASS |
| G1.3 train/name | normalized AUC >= raw AUC - 0.002 | raw=0.7958 norm=0.8882 (delta +0.0924) | PASS |
| G1.3 train/address | normalized AUC >= raw AUC - 0.002 | raw=0.9366 norm=0.9615 (delta +0.0249) | PASS |
| G1.1 test/source1 | rows out = rows in (exact) | in=1,732,544 out=1,732,544 (diff +0) | PASS |
| G1.1 test/source2 | rows out = rows in (exact) | in=4,887,273 out=4,887,273 (diff +0) | PASS |
| G1.1 test/source3 | rows out = rows in (exact) | in=5,082,316 out=5,082,316 (diff +0) | PASS |
| G1.2 test | below 0.500% | 0.1673% (19,576 names) | PASS |
