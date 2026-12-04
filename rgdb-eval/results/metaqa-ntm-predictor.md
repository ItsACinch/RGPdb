# Follow-up #1 gate A: predictor accuracy on non-templated (ntm) MetaQA

Pooled predictor per regime (no hop label at inference). Regime A trains on vanilla templates and predicts on ntm (the 'didn't retrain' deployment number); Regime B trains on ntm (the ceiling with in-domain data). Entities stay bracketed, so this isolates schedule prediction from real phrasing — not open-domain entity linking.

| hop | n | A exact | A first-hop | B exact | B first-hop |
|---:|---:|---:|---:|---:|---:|
| 1 | 9947 | 0.8151 | 0.8281 | 0.9936 | 0.9936 |
| 2 | 14872 | 0.6963 | 0.7315 | 0.9011 | 0.9016 |
| 3 | 14274 | 0.7992 | 0.8767 | 0.9963 | 0.9995 |

Exact = whole predicted relation schedule equals gold. First-hop = first predicted relation equals gold's. The A→B gap is the value of in-domain (non-templated) training data. Per-relation first-hop confusion is in the JSON companion.
