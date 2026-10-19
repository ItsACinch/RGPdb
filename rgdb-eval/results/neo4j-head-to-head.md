# RGDB vs Neo4j, head to head (2026-10-18)

`scripts/experiment_neo4j.py`. Neo4j 5.26.32 Community + Graph Data Science 2.13.14, in Docker (heap 4 GiB,
page cache 2 GiB) on the same machine (i9-13900K, 32 logical CPUs, Windows 11). Neo4j latency includes the
Bolt round trip on localhost. RGDB runs in the Python process.

## Quality, MetaQA (first 1,000 test questions per hop): MRR / Hits@1 / Hits@20

- **rgdb-schedule:** `core.propagate` with the predicted relation schedule and the trained relation matrix.
- **neo4j-cypher-chain:** a Cypher typed path pattern built from the same predicted schedule. Answers are ranked by
  the number of matching paths.
- **neo4j-gds-ppr:** `gds.pageRank.stream` with the topic entity as the source node (untyped).

| arm | 1-hop | 2-hop | 3-hop |
|---|---|---|---|
| rgdb-schedule | 0.999 / 0.999 / 0.999 | 0.996 / 0.994 / 0.999 | 0.868 / 0.775 / 0.990 |
| neo4j-cypher-chain | 0.999 / 0.999 / 0.999 | 0.995 / 0.995 / 0.995 | 0.903 / 0.826 / 1.000 |
| neo4j-gds-ppr | 0.957 / 0.931 / 0.997 | 0.220 / 0.010 / 0.935 | 0.281 / 0.172 / 0.611 |

## Latency, MetaQA: p50 ms / p95 ms / queries per second

The 1-client run covers all 3,000 questions; the 8- and 32-client runs use 600 mixed-hop questions.

| arm | 1 client | 8 clients | 32 clients |
|---|---|---|---|
| rgdb-schedule | 0.3 / 1.08 / 2434.2 | 0.31 / 6.98 / 2468.5 | 0.3 / 5.81 / 1918.7 |
| neo4j-cypher-chain | 1.5 / 2.58 / 534.4 | 4.46 / 17.21 / 1190.8 | 16.99 / 69.65 / 1227.0 |
| neo4j-gds-ppr | 81.68 / 91.43 / 12.1 | 271.65 / 291.35 / 29.3 | 1034.62 / 1123.22 / 30.8 |

## Latency, synthetic graph: 1M nodes, 8M edges, 16 relation types (p50 ms / p95 ms / qps)

Random seed and random 2-relation chain. Each engine runs the same 200 queries; GDS PageRank runs 40.

| arm | 1 client | 8 clients | 32 clients |
|---|---|---|---|
| rgdb-schedule | 0.05 / 0.27 / 10088.1 | 0.05 / 0.26 / 10139.3 | 0.05 / 0.27 / 8592.1 |
| neo4j-cypher-chain | 16.93 / 26.32 / 71.0 | 3.49 / 5.67 / 2111.9 | 11.59 / 21.59 / 1940.1 |
| neo4j-gds-ppr | 343.93 / 387.93 / 2.8 | 717.33 / 754.17 / 11.2 | 2654.32 / 2833.99 / 11.6 |

## Build, memory, disk

| | MetaQA (43k nodes, 269k edges) | synthetic (1M nodes, 8M edges) |
|---|---|---|
| RGDB build | 0.11 s | 2.66 s |
| RGDB graph memory | 3.5 MiB | 97.2 MiB |
| Neo4j load (LOAD CSV) | 4.4 s | 140.0 s |
| Neo4j GDS projection | 0.06 s, 6831 KiB | 0.5 s, 49 MiB |
| Neo4j JVM heap in use after load | 493 MiB | 1908 MiB |
| Neo4j container memory (as configured) | 5351 MiB (5326 MiB empty) | 5912 MiB |
| Neo4j store / transaction logs | 3.5 / 257.0 MiB | 422.2 / 3424.3 MiB |

## Reading

- **Given the same predicted chain, Cypher matches RGDB at 1 and 2 hops and beats it at 3 hops** (MRR 0.903 vs
  0.868, Hits@20 1.000 vs 0.990). Most of the quality comes from the schedule predictor, which feeds either engine.
  RGDB's soft scoring loses a little to exact path matching, ranked by path count, on MetaQA's clean KB.
- **Against PageRank, which is what Neo4j offers without a chain, typed RGDB wins by far:** 2-hop 0.996 vs 0.220,
  3-hop 0.868 vs 0.281. GDS PageRank also costs 82 ms per query on 43k nodes and 344 ms on 1M nodes, and peaks
  at about 30 and 11 queries per second.
- **RGDB is the faster engine for typed traversal:**
  - 0.3 ms vs 1.5 ms per query with one client on MetaQA;
  - about 2,400 vs 1,200 qps with 8 clients;
  - p95 at 32 clients is 5.8 ms vs 70 ms.
  - On the 1M graph: 10,100 vs 2,100 qps.
  - Neo4j scales across its server threads. RGDB's Python threads are held to one query at a time by the GIL, so
    its throughput is flat and multi-process serving would raise it.
- **Footprint:** RGDB holds 1M nodes and 8M edges in 97 MiB and builds them in 2.7 s. Neo4j takes 140 s to load
  them and uses 1.9 GiB of heap, a 422 MiB store and 3.4 GiB of transaction logs. Its container memory reflects
  the configured heap, so compare heap in use.
- **Caveats:**
  - one machine;
  - Neo4j untuned beyond memory settings, and loaded by LOAD CSV (`neo4j-admin import` would load faster);
  - the 1-client synthetic Cypher run was first, with a cold page cache (17 ms p50 vs 3.5 ms at 8 clients);
  - random chains on the synthetic graph reach few nodes, so those latencies are light queries for both engines;
  - MetaQA questions are templated, so the predictor is near-perfect here.

## Correction and native frontend (2026-10-18, later)

**Correction.** The RGDB numbers above came from a stale July 11 build of `_rgdb_core`, the one installed in the
rgp `.venv` from the main checkout. Today's source builds an engine that answers the same queries about 10 times
faster with identical answers: MetaQA MRR 0.9544 for both. The quality tables above are unaffected. Every RGDB
speed figure below uses the current build.

**The binding now releases the GIL** (`py.allow_threads` in `propagate`, `propagate_layered` and `Engine.query`).
From Python, throughput still plateaus near 20k queries per second. The engine call now takes 7–30 µs, so the
interpreter's own per-query work dominates (`scripts/bench_rgdb_threads.py`, `results/rgdb-threads.json`; labels
`gil-held` = July build, `new-build-gil-held`, `gil-released`).

**Native.** `rgdb/src/bin/benchmark_workload.rs` replays the identical exported workload (same graph, relation
matrix, seeds and predicted chains) on a rayon pool. MetaQA MRR 0.9544, the same as from Python.
Output: `results/rgdb-native.txt`.

| threads | MetaQA q/s | p50 / p95 µs | 1M-node q/s | p50 / p95 µs |
|---:|---:|---|---:|---|
| 1 | 43,941 | 18.0 / 59.5 | 184,880 | 3.5 / 14.1 |
| 8 | 316,932 | 19.4 / 65.5 | 1,411,373 | 3.5 / 14.2 |
| 32 | 760,150 | 29.9 / 100.6 | 2,857,306 | 4.5 / 20.2 |

Against Neo4j Cypher on the same chains (MetaQA, 8 / 32 clients: 1,191 / 1,227 q/s), native RGDB serves about
266 / 620 times the throughput. Neo4j's figures include the localhost Bolt round trip; RGDB's are in-process.

## Memory, CPU and disk (2026-10-18, `scripts/experiment_resources.py`, `scripts/experiment_neo4j_clean_disk.py`)

- **RGDB:** native replay process, sampled with psutil.
- **Neo4j:** container cgroup (`cpu.stat`, `memory.current`, `memory.stat`) plus JVM heap in use.
- **Disk and default-settings memory:** fresh containers, clean restart.
- Raw data: `resources.json`, `neo4j-clean.json`.

| | RGDB native | Neo4j 5 + GDS |
|---|---|---|
| Idle memory, empty | 4 MiB process | 893 MiB (default settings, no plugins) |
| Idle memory, MetaQA loaded | 13 MiB | 1.2 GiB (default settings + GDS; 200 MiB heap in use) |
| Idle memory, 1M nodes loaded | 203 MiB (graph about 110 MiB; rest is the raw edge buffer) | 1.6 GiB (default settings + GDS; 337 MiB heap in use) |
| Peak memory under load, 1M nodes | 274 MiB | 6.6 GiB (with 4 GiB heap configured) |
| Load, MetaQA | 0.01 s, about 0 CPU-s | 7.5 s, 29 CPU-s |
| Load, 1M nodes | 0.21 s, 0.2 CPU-s | 171 s, 330 CPU-s (LOAD CSV) |
| CPU per query, chain query, MetaQA | 30–36 µs | 1,450–3,030 µs (Cypher) |
| CPU per query, chain query, 1M nodes | 6–7 µs | 1,500–1,970 µs (Cypher) |
| CPU per query, PageRank | | 0.33–0.38 s (MetaQA), 1.5–2.1 s (1M) |
| Cores busy, 32 clients | 27 (742k q/s MetaQA, 3.8M q/s 1M) | Cypher 1.6–3.3 (client-limited), PageRank 11–25 |
| Disk, MetaQA | none (3 MiB edge file if kept) | 14 MiB store + 257 MiB transaction logs |
| Disk, 1M nodes | none (92 MiB edge file if kept) | 436 MiB store + 2.1 GiB transaction logs |

- **The Python Neo4j client was the throughput limit for Cypher.** The server stayed 1.6–4 cores busy, so compare
  CPU per query, not q/s. At its measured CPU per query, a fully loaded 32-core Neo4j would serve about
  10,000–20,000 Cypher queries/s, against 760,000 for native RGDB on MetaQA.
- **The Neo4j sampler is counted on Neo4j's side.** It reads cgroup files by `docker exec`, which runs inside the
  container, so its small CPU cost lands on Neo4j.
- **Earlier disk figures were inflated.** Neo4j does not shrink its store after a delete, so measurements in a
  reused container overstated it. Only the fresh-container figures above count.
