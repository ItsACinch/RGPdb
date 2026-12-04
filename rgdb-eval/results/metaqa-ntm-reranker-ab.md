# Follow-up #1 reranker A/B: full vs lean on real predicted schedules (ntm 3-hop)

Offline logistic reranker over the layered output, trained with the REAL predicted (imperfect) 3-hop schedule; the match feature reads the predicted schedule's last relation, never gold. `full` = per-depth + log-score + log-degree + dominant-relation one-hot + match; `lean` = per-depth + log-score + match.

| predictor regime | schedule-alone Hits@1 | full Hits@1 | lean Hits@1 |
|---|---:|---:|---:|
| A (train vanilla) | 0.6520 | 0.7380 | 0.5853 |
| B (train ntm) | 0.7773 | 0.8693 | 0.7233 |

n = 1500 test questions. Whichever of full/lean wins here, on real (structured) predictor error, is the feature set to keep.
