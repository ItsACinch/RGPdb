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
