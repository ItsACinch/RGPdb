# Non-templated (ntm) MetaQA evaluation — follow-up #1

Full deployable stack on the MetaQA ntm (paraphrased) split with a real text->schedule predictor. Regime A trains on vanilla templates (the 'didn't retrain' deployment number); Regime B trains on ntm (the ceiling).

## Predictor accuracy (regime A vs B)

| hop | A exact | A first-hop | B exact | B first-hop |
|---:|---:|---:|---:|---:|
| 1 | 0.8151 | 0.8281 | 0.9936 | 0.9936 |
| 2 | 0.6963 | 0.7315 | 0.9011 | 0.9016 |
| 3 | 0.7992 | 0.8767 | 0.9963 | 0.9995 |

## End-to-end retrieval quality


### 1-hop

| source | Hits@1 | MRR | Recall@20 |
|---|---:|---:|---:|
| none@predAk | 0.4487 | 0.5958 | 0.9564 |
| none@goldk | 0.4850 | 0.6328 | 0.9941 |
| predicted-A | 0.8800 | 0.9128 | 0.9920 |
| predicted-B | 0.9741 | 0.9853 | 0.9988 |
| gold | 0.9764 | 0.9870 | 0.9988 |

### 2-hop

| source | Hits@1 | MRR | Recall@20 |
|---|---:|---:|---:|
| none@predAk | 0.3326 | 0.5120 | 0.8271 |
| none@goldk | 0.3630 | 0.5529 | 0.8858 |
| predicted-A | 0.8393 | 0.8694 | 0.9155 |
| predicted-B | 0.9842 | 0.9873 | 0.9610 |
| gold | 0.9991 | 0.9995 | 0.9684 |

### 3-hop

| source | Hits@1 | MRR | Recall@20 |
|---|---:|---:|---:|
| none@predAk | 0.1734 | 0.3092 | 0.4159 |
| none@goldk | 0.1894 | 0.3356 | 0.4532 |
| predicted-A | 0.6616 | 0.7509 | 0.7364 |
| predicted-B | 0.7891 | 0.8763 | 0.8583 |
| gold | 0.7906 | 0.8777 | 0.8602 |

## Reranker feature set (full vs lean, real predicted 3-hop schedules)

| predictor regime | schedule-alone | full | lean |
|---|---:|---:|---:|
| A (train vanilla) | 0.6520 | 0.7380 | 0.5853 |
| B (train ntm) | 0.7773 | 0.8693 | 0.7233 |

## Scope and honesty framing

- **Entities stay bracketed** in ntm, so entity linking is free; this measures schedule prediction from non-templated phrasing, not open-domain retrieval.
- The relation vocabulary is a **closed set of 9** base relations (18 with inverses), of which MetaQA questions exercise 7 — no open-relation prediction.
- The real error mode is **whole-schedule** (a wrong predicted qtype flips the entire relation sequence coherently), which differs from the per-hop uniform corruption used in the earlier synthetic robustness sweep.
- ntm is a **controlled paraphrase** — an intermediate point between templated MetaQA and open-domain KGQA, not the latter.

