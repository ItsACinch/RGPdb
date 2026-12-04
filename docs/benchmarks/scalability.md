# RGDB scalability benchmark

Measured with `cargo run --release --bin benchmark_scale`. Latency is a
machine-specific snapshot; graph structure and analytic CSR memory are
reproducible from the arguments. This baseline uses the **sequential**
`propagate_layered` (before follow-up #4's parallelization).

**Machine:** 13th Gen Intel Core i9-13900K, 24 physical cores / 32 logical processors, ~64 GiB RAM, Windows 11 Pro (10.0.26220)
**Date:** 2026-07-12  •  **rgdb commit:** af4f9da

Both the 1M and 10M runs completed without dropping node count — no OOM or
excessive runtime was hit, so both rows below are the sizes specified in the
task brief.

| nodes | degree | edges | build | CSR mem | single-seed p50 | multi(8) p50 |
|------:|-------:|------:|------:|--------:|----------------:|-------------:|
| 1,000,000 | 8 | 7,999,920 | 136 ms | 110.6 MiB | 205 us | 1,693 us |
| 10,000,000 | 8 | 79,999,920 | 1,673 ms | 1,106.3 MiB | 243 us | 2,145 us |

### Raw output (sequential baseline)

```
$ cargo run --release --bin benchmark_scale -- --nodes 1000000 --degree 8 --relations 16 --seeds 8 --iters 50
== benchmark_scale: nodes=1000000 degree=8 relations=16 seeds=8 iters=50 max_depth=4 ==
graph: 1000000 nodes, 7999920 edges, build 136 ms
memory (analytic CSR): 110.6 MiB  (116.0 bytes/node)  [NodeProps=8B EdgeProps=8B]
query latency over 50 iters:
  single-seed   mean=     211us  p50=     205us  p95=     261us  reached~570
  multi(8)      mean=    1705us  p50=    1693us  p95=    1942us  reached~4663

$ cargo run --release --bin benchmark_scale -- --nodes 10000000 --degree 8 --relations 16 --seeds 8 --iters 20
== benchmark_scale: nodes=10000000 degree=8 relations=16 seeds=8 iters=20 max_depth=4 ==
graph: 10000000 nodes, 79999920 edges, build 1673 ms
memory (analytic CSR): 1106.3 MiB  (116.0 bytes/node)  [NodeProps=8B EdgeProps=8B]
query latency over 20 iters:
  single-seed   mean=     239us  p50=     243us  p95=     267us  reached~512
  multi(8)      mean=    2140us  p50=    2145us  p95=    2308us  reached~4607
```

### After parallelization (rayon fan-out over seeds)

`propagate_layered` now extracts a private per-seed `propagate_single_layered`
helper and drives it with `seeds.par_iter().map(...).reduce(...)`, mirroring
`propagate`'s existing parallel driver. Behavior-preserving: the two new
multi-seed tests (`layered_multiseed_matches_scalar_collapse`,
`layered_multiseed_is_deterministic`) pass identically before and after.

**Machine/date/commit:** same machine as above. **Date:** 2026-07-12  •  **rgdb commit:** 2ca1169 (pre-parallelization; this change lands on top)

| nodes | multi(8) p50 — sequential | multi(8) p50 — parallel | speedup |
|------:|--------------------------:|------------------------:|--------:|
| 1,000,000 | 1,693 us | 1,384 us | 1.22x |
| 10,000,000 | 2,145 us | 1,641 us | 1.31x |

Multi-seed p50 dropped by ~18-24% at both sizes — the rayon fan-out over 8
seeds is amortizing thread hand-off cost against real per-seed work (each
seed's walk reaches ~500+ nodes over 4 hops).

**Single-seed latency did *increase*, contrary to the "unchanged" expectation
going in** (205us -> ~305us at 1M, +50%; 243us -> ~312-332us at 10M, +28-37%,
reproduced across 2-3 repeated runs at each size — not noise). Root cause:
`propagate_layered` now unconditionally routes every call, including
single-seed ones, through `seeds.par_iter().map().reduce()`. Even with only
one element, this pays rayon's parallel-iterator dispatch overhead (splitter
setup, potential thread-pool handoff, closure/reduce-identity allocation)
that the old plain `for` loop never incurred. `propagate` (the scalar
sibling this mirrors) has had the same unconditional `par_iter()` shape all
along, so this is a pre-existing, accepted cost of that pattern, not a new
architectural choice made here — but it's worth flagging since the brief's
prediction was wrong for this workload/machine. Net effect at both graph
sizes: multi-seed queries get faster, single-seed queries get slower; total
benefit depends on the seed-count mix of real traffic. Not addressed here
(brief scope is "propagate_single_layered + parallel propagate_layered,
nothing more" — a seed-count threshold to skip rayon for `seeds.len() == 1`
would be a follow-up, not part of this behavior-preserving refactor).

### Raw output (parallel)

```
$ cargo run --release --bin benchmark_scale -- --nodes 1000000 --degree 8 --relations 16 --seeds 8 --iters 50
== benchmark_scale: nodes=1000000 degree=8 relations=16 seeds=8 iters=50 max_depth=4 ==
graph: 1000000 nodes, 7999920 edges, build 159 ms
memory (analytic CSR): 110.6 MiB  (116.0 bytes/node)  [NodeProps=8B EdgeProps=8B]
query latency over 50 iters:
  single-seed   mean=     311us  p50=     307us  p95=     387us  reached~570
  multi(8)      mean=    1408us  p50=    1384us  p95=    1708us  reached~4663

$ cargo run --release --bin benchmark_scale -- --nodes 10000000 --degree 8 --relations 16 --seeds 8 --iters 20
== benchmark_scale: nodes=10000000 degree=8 relations=16 seeds=8 iters=20 max_depth=4 ==
graph: 10000000 nodes, 79999920 edges, build 1750 ms
memory (analytic CSR): 1106.3 MiB  (116.0 bytes/node)  [NodeProps=8B EdgeProps=8B]
query latency over 20 iters:
  single-seed   mean=     310us  p50=     312us  p95=     365us  reached~512
  multi(8)      mean=    1652us  p50=    1641us  p95=    2121us  reached~4607
```

Repeat runs (confirming the above is not noise):

```
$ cargo run --release --bin benchmark_scale -- --nodes 1000000 --degree 8 --relations 16 --seeds 8 --iters 50
  single-seed   mean=     305us  p50=     304us  p95=     359us  reached~570
  multi(8)      mean=    1364us  p50=    1317us  p95=    1641us  reached~4663

$ cargo run --release --bin benchmark_scale -- --nodes 10000000 --degree 8 --relations 16 --seeds 8 --iters 20
  single-seed   mean=     332us  p50=     332us  p95=     376us  reached~512
  multi(8)      mean=    1701us  p50=    1714us  p95=    2003us  reached~4607
```

### Single-seed fast path (skip rayon fan-out for 0/1 seeds)

`propagate_layered` now branches on `seeds.len() <= 1`: 0 or 1 seeds call
`propagate_single_layered` directly (no `par_iter`), and only 2+ seeds go
through the `par_iter().map().reduce()` fan-out. Output is byte-identical at
every seed count — a single-element reduce was already producing the same
maps, so this removes rayon dispatch overhead without changing behavior. All
18 propagation tests (including the two multi-seed equivalence/determinism
tests added by the parallelization) and the full 107-test rgdb suite pass
unchanged.

**Machine/date/commit:** same machine as above. **Date:** 2026-07-12  •
**rgdb commit:** 0a5a24d (parallelized, pre-fast-path; this change lands on
top).

| nodes | single-seed p50 — regressed (parallel, no fast path) | single-seed p50 — fast path (this fix) | single-seed p50 — original sequential baseline | multi(8) p50 — fast path (this fix) |
|------:|---:|---:|---:|---:|
| 1,000,000 | ~305-311 us | 176-199 us | 205 us | 1,223-1,276 us |
| 10,000,000 | ~310-332 us | 236 us | 243 us | 1,503 us |

Single-seed latency is restored to (and at 1M slightly better than) the
pre-parallelization sequential baseline, while multi-seed keeps its speedup
over the sequential baseline (1M: 1,693us -> ~1,223-1,276us, ~1.3-1.4x;
10M: 2,145us -> 1,503us, ~1.4x) — comparable to or better than the
regressed-parallel multi-seed numbers, since removing the single-seed branch
overhead doesn't touch the `seeds.len() >= 2` path at all; the difference
between this fix's multi(8) numbers and the earlier parallel-baseline
multi(8) numbers (1,384us / 1,641us) is normal run-to-run variance, not a
behavior change.

### Raw output (single-seed fast path)

```
$ cargo run --release --bin benchmark_scale -- --nodes 1000000 --degree 8 --relations 16 --seeds 8 --iters 50
graph: 1000000 nodes, 7999920 edges, build 133 ms
memory (analytic CSR): 110.6 MiB  (116.0 bytes/node)  [NodeProps=8B EdgeProps=8B]
query latency over 50 iters:
  single-seed   mean=     188us  p50=     176us  p95=     257us  reached~570
  multi(8)      mean=    1305us  p50=    1276us  p95=    1501us  reached~4663

$ cargo run --release --bin benchmark_scale -- --nodes 1000000 --degree 8 --relations 16 --seeds 8 --iters 50
graph: 1000000 nodes, 7999920 edges, build 137 ms
memory (analytic CSR): 110.6 MiB  (116.0 bytes/node)  [NodeProps=8B EdgeProps=8B]
query latency over 50 iters:
  single-seed   mean=     207us  p50=     199us  p95=     258us  reached~570
  multi(8)      mean=    1247us  p50=    1223us  p95=    1467us  reached~4663

$ cargo run --release --bin benchmark_scale -- --nodes 10000000 --degree 8 --relations 16 --seeds 8 --iters 20
graph: 10000000 nodes, 79999920 edges, build 1600 ms
memory (analytic CSR): 1106.3 MiB  (116.0 bytes/node)  [NodeProps=8B EdgeProps=8B]
query latency over 20 iters:
  single-seed   mean=     233us  p50=     236us  p95=     256us  reached~512
  multi(8)      mean=    1493us  p50=    1503us  p95=    1665us  reached~4607
```
