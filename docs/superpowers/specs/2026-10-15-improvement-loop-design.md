# RGDB improvement loop: multi-dataset suite, gate, miss attribution

**Date:** 2026-10-15 · **Status:** design, awaiting review
**Related:** brain spec `D:\repos\LLM\brain\docs\specs\2026-10-15-brain-design.md` (a data source for this loop);
ACinch notebooks `D:\repos\ACinch\notebooks\docs\ml-findings.md` (second real-data test bed);
`2026-07-10-deferred-query-conditioned-refraction.md` (replacement gate).

## 1. Purpose

Make RGDB measurably better than the strongest non-RGDB baseline, **(plain PPR + time + a strong text-embedding vector baseline)**, on held-out data from more than one real dataset. The improvements should come from a repeatable loop, not one-off experiments.

### What the evidence says today

MetaQA (`rgdb-eval/results/`) and the ACinch personal graph (`notebooks/docs/ml-findings.md`, notebooks 05–10) agree:

| Lever | MetaQA | ACinch personal graph |
|---|---|---|
| Per-query relation schedule | 2-hop Hits@1 0.36 → 0.84 with a predicted schedule (ntm) | message context AP 0.466 → 0.531 on test |
| Global refraction / learned matrix / depth profiles / reranker | no gain | "did nothing" |
| Time (kernel + recency fusion) | n/a | AP 0.32 → 0.47–0.53; **largest single lever**, engine-agnostic |
| Engine vs plain PPR on same graph | — | quality equal, RGDB 2–25× faster |
| Small dev sets | — | 20-query dev picked a pruning value that collapsed on test |

Open finding: the gold schedule *finds* answers (recall 1.0) but its 3-hop MRR (0.258) is below untyped PPR (0.279). The suspect is the sum-over-paths accumulation rule (deferred spec, replacement gate).

## 2. The loop

```
 datasets (frozen dev/test) ──► suite run ──► scoreboard + miss attribution
        ▲                                         │
        │                                         ▼
 new data (brain logs,            hypothesis (predicted effect written first)
 notebook labels)                                 │
        ▲                                         ▼
        └──── graph-miss link proposals ◄── rgp branch ──► gate ──► keep / revert, verdict recorded
```

**Driver:** Phase A is hand-run: each hypothesis is a short spec, then an rgp branch, then `rgdb-eval suite`, then a verdict. Phase B starts after **three consecutive hand-run cycles** in which the gate's dev verdict matched the test verdict. In Phase B an agent takes the top backlog item, implements it on a branch, runs the suite overnight, and writes the verdict. The owner accepts or rejects it, and it never merges on its own.

## 3. Common dataset format

The format extends `rgdb_eval.dataset` and stays backwards compatible: new fields are optional, and MetaQA loaders are unchanged.

```python
@dataclass
class TypedGraph:                       # existing fields unchanged
    ...
    node_types: list[str] | None = None        # per node
    node_times: list[float] | None = None      # unix seconds; None = timeless

@dataclass
class Question:                         # existing fields unchanged
    ...
    qid: str = ""
    seeds: list[tuple[int, float]] | None = None   # given seeds; None = derive from topic_id
    as_of: float | None = None                      # query time, for time kernels and leakage checks
    split: str = ""                                 # "train" | "dev" | "test"
```

On disk, a dataset is a folder with `graph.jsonl` (one `{"node"}` or `{"edge"}` per line), `questions.jsonl`, and `meta.json` (name, source, licence/privacy class, split rule, creation commit). Loader: `rgdb_eval.suite.load_dataset(path) -> (TypedGraph, list[Question])`.

**Privacy classes:** `public` (MetaQA) can be committed. `private` (acinch-personal, brain-*) lives only under `RGDB_PRIVATE_DATA` (default `D:\repos\rgp-private-data`, outside every repo). The suite refuses to write a private dataset's per-question rows into `rgdb-eval/results/`, and only aggregate tables are committed.

## 4. Datasets

| Name | Source | Exporter | Split rule |
|---|---|---|---|
| `metaqa-vanilla`, `metaqa-ntm` | existing loaders | `rgdb_eval.metaqa` | existing |
| `acinch-t1` (related people), `acinch-t2` (message context, threads only) | notebooks `data/ml/<user>/*.parquet` via `lib/entity_graph.py` | `notebooks/lib/export_rgdb_suite.py` (new) | existing q-boundaries (train q20–q45, dev q45–q60, test > q60) |
| `brain-<org>-synthetic` | brain notes + LLM questions | `brain eval export` (brain plan 2) | by note hash, 60/20/20 |
| `brain-<org>-logged` | brain query logs with usage labels | `brain eval export` | by time: oldest 60% train, next 20% dev, newest 20% test; frozen once written |

`acinch-t2` uses the clean `AP_threads` label (email/chat only). Meeting positives are excluded because the engagement edge leaks the label (notebook 10 caveat).

**Minimum dev size:** a dataset's dev split must have ≥ 100 questions before it can gate a change. Smaller sets report results but cannot accept anything.

## 5. Contenders

Every suite run includes:

- `vector`: text-embedding similarity only. The embedder is configurable, and runs record which one was used. The default comparison set is `nomic-embed-text`, `qwen3-embedding:0.6b`, `qwen3-embedding:4b`, `embeddinggemma`.
- `ppr`: plain personalized PageRank (scipy) on the same graph and seeds.
- `ppr+time`: PPR with the notebooks' time kernel and recency fusion (7-day kernel, 1:1 RRF).
- `rgdb-uniform`, `rgdb-schedule` (gold or predicted schedule, no refraction), `rgdb-refraction`.
- `rgdb-*+time`: once native time lands (§7), the native version; until then, the same post-hoc fusion as `ppr+time`.
- `fused`: a learned pointwise ranker over contender scores (the notebook-10 recipe), so "graph adds value on top of a strong vector baseline" is measured directly.

The **baseline to beat** for each dataset is the best non-RGDB contender on its dev split.

## 6. Scoreboard, gate and miss attribution

**Metrics:** Hits@1, MRR, Recall@k, and AP where the dataset has graded relevance. Per-question rows are kept for bootstrap.

**Gate:** a hypothesis names one *target dataset* and a *predicted effect* (metric, direction, size) before any code is written. It is accepted only if all of these hold:
1. **target dev:** the paired-bootstrap 95% CI of (candidate − current RGDB default) excludes zero in the predicted direction;
2. **no regression:** on every other gating dataset, the CI's lower bound is ≥ −0.01 on the primary metric;
3. **test once:** after acceptance, test runs once per dataset. If test contradicts dev in sign on the target, the change is reverted and the gate is flagged for review;
4. **verdict recorded:** `rgdb-eval/results/loop/<date>-<slug>.md` gets the prediction, the dev and test tables, the miss-attribution delta and keep/revert. Losses are recorded too.

**Miss attribution:** for every question whose gold answer is not at rank 1:

| Class | Test | Points to |
|---|---|---|
| `graph` | no path from any seed to any gold node within `max_depth` in the unpruned graph | data: missing link or entity (brain: emit a link proposal) |
| `seed` | a path exists, but the seed set misses the best entry point (gold reachable from the gold topic but not from the given or derived seeds) | seeding: embedder, aliases, name match |
| `reach` | a path exists from the seeds, but the gold node gets zero mass (pruned by `min_intensity`, or by schedule/refraction ≈ 0) | propagation parameters, accumulation rule |
| `rank` | the gold node has mass, but is outranked | fusion, time, status prior, reranker |

The scoreboard shows the class mix per dataset and contender, and its change after each hypothesis. A hypothesis should say which class it expects to shrink.

**Command:** `python -m rgdb_eval.suite run [--datasets …] [--contenders …] [--split dev|test]` writes `results/loop/scoreboard-<date>.md` (aggregates) and, for private datasets, per-question rows under `RGDB_PRIVATE_DATA/runs/`.

## 7. Initial hypothesis backlog (ordered by evidence)

1. **Native time.** Add `node_times` to the graph and a time kernel inside propagation, either as emission (seed and node luminance decaying with `|as_of − t|`) or as per-hop attenuation. *Prediction:* `rgdb+time-native` ≥ `ppr+time` on `acinch-t2` dev AP_threads, with shrinking `rank` misses. Time is the largest lever, so making it native is RGDB's best chance to beat the strongest baseline rather than just tie it.
2. **Schedule predictor from text.** Train on `metaqa-ntm` and `brain-*-logged` (question → relation schedule), and evaluate end to end as in `ntm_eval.py`. *Prediction:* it closes ≥ 50% of the predicted-A to gold gap at 3 hops on `metaqa-ntm` and beats `rgdb-uniform` on `brain-*-logged`.
3. **Accumulation rule.** Compare max-path and depth-normalized accumulation with sum-over-paths, under the gold schedule. *Prediction:* 3-hop MRR under the gold schedule beats untyped PPR's 0.279 on `metaqa-vanilla` (the deferred spec's replacement gate) with shrinking `rank` misses.
4. **Refraction on a rich vocabulary.** Run one honest test on `brain-*` datasets, whose relations (`caused_by`, `supersedes`, `blocks`, …) are more distinct than people-graph edges. *Prediction:* `rgdb-refraction` > `rgdb-schedule` on `brain-*-logged` dev MRR. If it fails, refraction is retired from the default path (kept as an option) and the README says so.

Later items join the backlog only with a written prediction and an evidence pointer.

## 8. Changes this requires elsewhere

- **Brain plan 1 (logging):** each `brain_ask` logs the top 50 candidates with component scores (`graph`, `vector`, `name`), the seeds and their weights, the schedule, the ranker, the embedder model and a `graph_version` (hash of the note files), so misses can be classified offline and replayed.
- **Brain plan 2:** `brain eval export <org>` writes the §3 format into `RGDB_PRIVATE_DATA/brain-<org>-{synthetic,logged}/`.
- **Notebooks:** `lib/export_rgdb_suite.py` writes `acinch-t1` and `acinch-t2` from the existing parquet files and `entity_graph.py`. It never copies message bodies, only node ids, types, times and edges. Person nodes are exported as opaque ids.

## 9. Out of scope

Phase B agent harness implementation (designed after Phase A's three cycles), GPU/CUDA, new public datasets beyond MetaQA, any change to the RGDB on-disk format.

## 10. Testing

- Unit: dataset round-trip (write → load → identical), split freezing (re-export never moves test rows), bootstrap CI on a synthetic known-difference case, each miss class on a 6-node fixture graph.
- Privacy: the suite refuses to write per-question rows of a `private` dataset under `rgdb-eval/results/`.
- Smoke: `suite run --datasets metaqa-vanilla --split dev` on a 200-question sample in under 2 minutes.
