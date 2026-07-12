# Follow-up #1 end-to-end: deployable stack on non-templated (ntm) MetaQA

Per hop, Hits@1 / MRR / Recall@20 for four schedule sources. `none@predAk` = no relation steering, readout depth = regime-A predicted hop count; `none@goldk` = no steering at the true depth (reference); `predicted-A/B` = the two predictor regimes; `gold` = oracle schedule ceiling. Real predictor errors flow end-to-end (whole-schedule, not per-hop synthetic).


## 1-hop (n=9947)

| source | Hits@1 | MRR | Recall@20 |
|---|---:|---:|---:|
| none@predAk | 0.4487 | 0.5958 | 0.9564 |
| none@goldk | 0.4850 | 0.6328 | 0.9941 |
| predicted-A | 0.8800 | 0.9128 | 0.9920 |
| predicted-B | 0.9741 | 0.9853 | 0.9988 |
| gold | 0.9764 | 0.9870 | 0.9988 |

## 2-hop (n=14872)

| source | Hits@1 | MRR | Recall@20 |
|---|---:|---:|---:|
| none@predAk | 0.3326 | 0.5120 | 0.8271 |
| none@goldk | 0.3630 | 0.5529 | 0.8858 |
| predicted-A | 0.8393 | 0.8694 | 0.9155 |
| predicted-B | 0.9842 | 0.9873 | 0.9610 |
| gold | 0.9991 | 0.9995 | 0.9684 |

## 3-hop (n=14274)

| source | Hits@1 | MRR | Recall@20 |
|---|---:|---:|---:|
| none@predAk | 0.1734 | 0.3092 | 0.4159 |
| none@goldk | 0.1894 | 0.3356 | 0.4532 |
| predicted-A | 0.6616 | 0.7509 | 0.7364 |
| predicted-B | 0.7891 | 0.8763 | 0.8583 |
| gold | 0.7906 | 0.8777 | 0.8602 |

Read the `predicted-A` row as the realistic deployment number and the gap to `gold` as the cost of predictor error on real phrasing.
