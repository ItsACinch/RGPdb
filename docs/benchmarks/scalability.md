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
