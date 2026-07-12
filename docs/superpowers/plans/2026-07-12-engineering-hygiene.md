# RGDB Follow-up #4: Engineering Hygiene Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the three engineering-hygiene items — parallelize `propagate_layered`, persist depth-profile + reranker state in save/load, and add a large-graph latency/memory benchmark — without changing any query result.

**Architecture:** Three independent changes in the `rgdb` crate plus one binding mirror in `rgdb-python`, built measure-first: the benchmark lands first so it can measure the parallelism fix before and after.

**Tech Stack:** Rust, `rayon` (existing dep), `byteorder` (existing, used by the component save/load formats), `criterion` (existing dev-dep, only a file rename).

## Global Constraints

- **No query-result behavior change.** The parallel `propagate_layered` must equal the trusted scalar `propagate()` path collapsed with uniform weights within `1e-6`; `query()` and `record_feedback` semantics stay identical.
- **`max_depth` is fixed at 4** in the engine; persistence validation uses this literal.
- **Reranker and depth-profile learning stay OFF by default** (`EngineConfig::default()`), unchanged. Persistence stores/restores their *state*; the flags still gate whether it is *applied*.
- **`save`/`load` keep returning `Result<_, TransitionError>`** — extend `TransitionError` with `#[from]` variants, do not replace it. The Python binding does `.map_err(|e| …format!("{e}"))`, so a Display-able error keeps it compiling.
- **No new runtime dependencies.** Benchmark memory is analytic (`std::mem::size_of` × CSR counts).
- **Determinism where observable:** the synthetic graph generator is a pure function of its arguments; latency is recorded as a dated, machine-labeled snapshot.
- Branch `feature/rgdb-self-learning-loop`. Nothing merged or pushed.

**Key existing signatures (verbatim, for reference):**
- `Graph::from_adjacency(num_nodes: usize, adj: Vec<Vec<(NodeId, EdgeProps)>>, default_node_props: NodeProps) -> Result<Graph, GraphError>`
- `Graph::num_nodes() -> usize`, `num_edges() -> usize`, `row_ptr() -> &[usize]`, `col_idx() -> &[NodeId]`, `neighbors(u: NodeId) -> impl Iterator<Item=(NodeId, EdgeProps)>`
- `NodeId = u32`, `RelationId = u16`, `RoomId = u32`; `NodeProps { reflection, refraction_index }`; `EdgeProps { attenuation, relation, is_portal }`
- `RelationVocab::uniform(n)` → names `r0..r{n-1}`, all-ones matrix; `names() -> &[String]`
- `RgdbEngine::new(graph, vocab_prior, cfg: TransitionConfig)`, `with_engine_config(graph, vocab_prior, cfg, engine_cfg: EngineConfig)`, `query(&[(NodeId,f32)], Option<RelationId>, Option<usize>, &PropagationParams) -> QueryResult { ranked, query_id }`
- `SCHEDULE_FLOOR: f32 = 0.05`; `type FrontierKey = (NodeId, Option<RelationId>)`; `use hashbrown::HashMap` (all in propagation.rs)
- `TransitionError { BadShape, RelationCoverage, Io(#[from] io::Error), Corrupt(String) }`
- `DepthProfileStore::save(&self,&str)`, `::load(&str) -> Result<Self, DepthProfileError>`, `max_depth() -> usize`, `weights_for(hop) -> DepthWeights`
- `Reranker::save(&self,&str)`, `::load(&str) -> Result<Self, RerankerError>`, `::new(n_relations, max_depth, cfg)`; private fields `n_relations, max_depth, dim, w: Vec<f32>, b: f32, cfg`

---

## Task 1: Scalability benchmark bin + bench rename

**Files:**
- Create: `rgdb/src/bin/benchmark_scale.rs` (auto-discovered bin — do NOT add a `[[bin]]` entry to Cargo.toml; autodiscovery would then error on a duplicate)
- Rename: `rgdb/benches/directional_luminance.rs` → `rgdb/benches/propagation.rs`
- Modify: `rgdb/Cargo.toml` (the `[[bench]]` name only)
- Create: `docs/benchmarks/scalability.md`

**Interfaces:**
- Consumes: existing public API only (`Graph`, `RgdbEngine`, `RelationVocab`, `PropagationParams`).
- Produces: nothing later tasks import. Task 2 re-runs this bin.

- [ ] **Step 1: Write the failing tests (in the bin file)**

Create `rgdb/src/bin/benchmark_scale.rs` with ONLY the helpers + tests first (add `main` in Step 3). Full helper code is in Step 3; for now write the two helper fns `build_synthetic` and `csr_memory_bytes` (copy them verbatim from Step 3) plus the imports they need and this test module:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_graph_has_expected_shape() {
        let g = build_synthetic(1000, 8, 16);
        assert_eq!(g.num_nodes(), 1000);
        assert!(g.num_edges() <= 1000 * 8, "edges {} exceed nodes*degree", g.num_edges());
        for u in 0..g.num_nodes() as u32 {
            for (v, ep) in g.neighbors(u) {
                assert_ne!(v, u, "self-loop at {u}");
                assert!((ep.relation as usize) < 16, "relation {} out of range", ep.relation);
            }
        }
    }

    #[test]
    fn synthetic_graph_is_deterministic() {
        let a = build_synthetic(500, 6, 8);
        let b = build_synthetic(500, 6, 8);
        assert_eq!(a.num_edges(), b.num_edges());
        assert_eq!(a.row_ptr(), b.row_ptr());
        assert_eq!(a.col_idx(), b.col_idx());
    }

    #[test]
    fn csr_memory_matches_hand_calc() {
        let g = build_synthetic(100, 4, 8);
        let n = g.num_nodes();
        let e = g.num_edges();
        let expected = (n + 1) * std::mem::size_of::<usize>()
            + e * std::mem::size_of::<NodeId>()
            + n * std::mem::size_of::<NodeProps>()
            + e * std::mem::size_of::<EdgeProps>()
            + n * std::mem::size_of::<RoomId>();
        assert_eq!(csr_memory_bytes(&g), expected);
    }
}
```

A bin with no `main` will not compile, so temporarily add `fn main() {}` above the tests for this step.

- [ ] **Step 2: Run the tests to verify they pass with the helpers**

Run: `cargo test --bin benchmark_scale`
Expected: 3 tests pass. (These are characterization tests over the helper fns; they should pass immediately once the helpers are written correctly. If any fail, fix the helper, not the test.)

- [ ] **Step 3: Write the full bin (replace the temporary `fn main`)**

Replace the temporary `fn main() {}` with the real program; the final file is:

```rust
//! Large-graph scalability benchmark: build time, analytic CSR memory, and
//! single/multi-seed query latency at configurable node counts. Deterministic
//! synthetic graph (no RNG dependency). Run with `--release`.
//!
//!   cargo run --release --bin benchmark_scale -- --nodes 1000000 --degree 8 \
//!       --relations 16 --seeds 8 --iters 50 --max-depth 4

use std::time::Instant;

use rgdb::engine::RgdbEngine;
use rgdb::graph::{EdgeProps, Graph, NodeId, NodeProps, RoomId};
use rgdb::propagation::PropagationParams;
use rgdb::relation::RelationVocab;
use rgdb::transitions::TransitionConfig;

/// Deterministic synthetic CSR graph: `nodes` nodes, each emitting up to `degree`
/// out-edges. Destination of out-edge `j` from `u` is a fixed hash mod `nodes`
/// (self-loops dropped); relation = `(u + j) % relations`. Identical output for
/// identical arguments — no RNG.
fn build_synthetic(nodes: usize, degree: usize, relations: usize) -> Graph {
    let mut adj: Vec<Vec<(NodeId, EdgeProps)>> = Vec::with_capacity(nodes);
    for u in 0..nodes {
        let mut row = Vec::with_capacity(degree);
        for j in 0..degree {
            let dst = u
                .wrapping_mul(2_654_435_761)
                .wrapping_add(j.wrapping_mul(2_246_822_519))
                % nodes;
            if dst == u {
                continue;
            }
            let relation = ((u + j) % relations) as u16;
            row.push((dst as NodeId, EdgeProps { attenuation: 0.1, relation, is_portal: false }));
        }
        adj.push(row);
    }
    Graph::from_adjacency(nodes, adj, NodeProps::default())
        .expect("synthetic graph is within MAX_NODES/MAX_EDGES")
}

/// Analytic CSR footprint in bytes: the five owned arrays, sized by count ×
/// `size_of`. Excludes transient query allocations.
fn csr_memory_bytes(graph: &Graph) -> usize {
    let n = graph.num_nodes();
    let e = graph.num_edges();
    (n + 1) * std::mem::size_of::<usize>()      // row_ptr
        + e * std::mem::size_of::<NodeId>()      // col_idx
        + n * std::mem::size_of::<NodeProps>()   // node_props
        + e * std::mem::size_of::<EdgeProps>()   // edge_props
        + n * std::mem::size_of::<RoomId>()      // room_map
}

fn arg_usize(args: &[String], flag: &str, default: usize) -> usize {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn percentile(sorted_micros: &[u128], p: f64) -> u128 {
    if sorted_micros.is_empty() {
        return 0;
    }
    let idx = ((p * (sorted_micros.len() - 1) as f64).round() as usize).min(sorted_micros.len() - 1);
    sorted_micros[idx]
}

fn time_queries(
    engine: &RgdbEngine,
    seeds_per_query: &[Vec<(NodeId, f32)>],
    params: &PropagationParams,
) -> (Vec<u128>, usize) {
    let mut lat = Vec::with_capacity(seeds_per_query.len());
    let mut reached_total = 0usize;
    for seeds in seeds_per_query {
        let t = Instant::now();
        let r = engine.query(seeds, Some(0), None, params);
        lat.push(t.elapsed().as_micros());
        reached_total += r.ranked.len();
    }
    lat.sort_unstable();
    let mean_reached = if seeds_per_query.is_empty() { 0 } else { reached_total / seeds_per_query.len() };
    (lat, mean_reached)
}

fn report(label: &str, lat: &[u128], mean_reached: usize) {
    let mean = if lat.is_empty() { 0 } else { lat.iter().sum::<u128>() / lat.len() as u128 };
    println!(
        "  {label:<12}  mean={mean:>8}us  p50={:>8}us  p95={:>8}us  reached~{mean_reached}",
        percentile(lat, 0.50),
        percentile(lat, 0.95),
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let nodes = arg_usize(&args, "--nodes", 1_000_000);
    let degree = arg_usize(&args, "--degree", 8);
    let relations = arg_usize(&args, "--relations", 16);
    let n_seeds = arg_usize(&args, "--seeds", 8);
    let iters = arg_usize(&args, "--iters", 50);
    let max_depth = arg_usize(&args, "--max-depth", 4);

    println!(
        "== benchmark_scale: nodes={nodes} degree={degree} relations={relations} \
         seeds={n_seeds} iters={iters} max_depth={max_depth} =="
    );

    let t = Instant::now();
    let graph = build_synthetic(nodes, degree, relations);
    let build_ms = t.elapsed().as_millis();
    let mem = csr_memory_bytes(&graph);
    println!("graph: {} nodes, {} edges, build {} ms", graph.num_nodes(), graph.num_edges(), build_ms);
    println!(
        "memory (analytic CSR): {:.1} MiB  ({:.1} bytes/node)  [NodeProps={}B EdgeProps={}B]",
        mem as f64 / (1024.0 * 1024.0),
        mem as f64 / nodes as f64,
        std::mem::size_of::<NodeProps>(),
        std::mem::size_of::<EdgeProps>(),
    );

    let vocab = RelationVocab::uniform(relations);
    let engine = RgdbEngine::new(graph, vocab, TransitionConfig::default());
    let params = PropagationParams { max_depth, min_intensity: 1e-3, depth_weights: None, schedule: None };

    let stride = (nodes / iters.max(1)).max(1);
    let single: Vec<Vec<(NodeId, f32)>> =
        (0..iters).map(|i| vec![(((i * stride) % nodes) as NodeId, 1.0)]).collect();
    let multi: Vec<Vec<(NodeId, f32)>> = (0..iters)
        .map(|i| (0..n_seeds).map(|s| ((((i * stride) + s * 7) % nodes) as NodeId, 1.0)).collect())
        .collect();

    // Warm-up before timing (populate query cache / page in memory).
    let _ = engine.query(&single[0], Some(0), None, &params);

    let (s_lat, s_reached) = time_queries(&engine, &single, &params);
    let (m_lat, m_reached) = time_queries(&engine, &multi, &params);
    println!("query latency over {iters} iters:");
    report("single-seed", &s_lat, s_reached);
    report(&format!("multi({n_seeds})"), &m_lat, m_reached);
}
```

- [ ] **Step 4: Verify the whole crate + tests build**

Run: `cargo build --release --bin benchmark_scale`
Expected: builds clean (no warnings about unused imports).
Run: `cargo test --bin benchmark_scale`
Expected: 3 tests pass.

- [ ] **Step 5: Rename the stale criterion bench**

Run:
```bash
git mv rgdb/benches/directional_luminance.rs rgdb/benches/propagation.rs
```
Then edit `rgdb/Cargo.toml`, changing ONLY the bench name:
```toml
[[bench]]
name = "propagation"
harness = false
```
Verify it still compiles:
Run: `cargo bench --no-run`
Expected: benches build without error.

- [ ] **Step 6: Run the benchmark and capture baseline numbers**

Run (1M — fast):
```bash
cargo run --release --bin benchmark_scale -- --nodes 1000000 --degree 8 --relations 16 --seeds 8 --iters 50
```
Run (10M — needs ~2–3 GB transient RAM; if it OOMs, use the largest `--nodes` that fits and note that size):
```bash
cargo run --release --bin benchmark_scale -- --nodes 10000000 --degree 8 --relations 16 --seeds 8 --iters 20
```
Create `docs/benchmarks/scalability.md` filled with the REAL output (this is measured data, not a placeholder — paste actual stdout):

```markdown
# RGDB scalability benchmark

Measured with `cargo run --release --bin benchmark_scale`. Latency is a
machine-specific snapshot; graph structure and analytic CSR memory are
reproducible from the arguments. This baseline uses the **sequential**
`propagate_layered` (before follow-up #4's parallelization).

**Machine:** <CPU model, physical cores, RAM, OS>
**Date:** 2026-07-12  •  **rgdb commit:** <short hash at time of run>

| nodes | degree | edges | build | CSR mem | single-seed p50 | multi(8) p50 |
|------:|-------:|------:|------:|--------:|----------------:|-------------:|
| 1,000,000 | 8 | … | … ms | … MiB | … us | … us |
| 10,000,000 | 8 | … | … ms | … MiB | … us | … us |

### Raw output (sequential baseline)

```
<paste the two runs' stdout verbatim>
```
```

- [ ] **Step 7: Commit**

```bash
git add rgdb/src/bin/benchmark_scale.rs rgdb/benches/propagation.rs rgdb/Cargo.toml docs/benchmarks/scalability.md
git commit -m "feat(rgdb): scalability benchmark bin + rename stale directional_luminance bench"
```

---

## Task 2: Parallelize `propagate_layered` over seeds

**Files:**
- Modify: `rgdb/src/propagation.rs` (the `propagate_layered` fn, ~lines 167-256; add a private helper; new tests)
- Modify: `docs/benchmarks/scalability.md` (append the parallel/after numbers)

**Interfaces:**
- Consumes: nothing new.
- Produces: `propagate_layered` — **unchanged signature and `LayeredResult` shape**. New private `propagate_single_layered` (not exported).

- [ ] **Step 1: Write the failing tests**

Add to the `#[cfg(test)] mod tests` in `rgdb/src/propagation.rs`. These use the existing test helpers in that module (`chain3()` graph builder etc. exist; if you need a multi-seed graph, build one inline as below):

```rust
// Multi-seed layered accumulation must equal the trusted scalar propagate() path
// (independent implementation) collapsed with uniform weights, for every node.
#[test]
fn layered_multiseed_matches_scalar_collapse() {
    // 6-node graph with two relations and branching, exercised from 3 seeds.
    let e = |dst: NodeId, rel: RelationId| (dst, EdgeProps { attenuation: 0.1, relation: rel, is_portal: false });
    let g = Graph::from_adjacency(
        6,
        vec![
            vec![e(1, 0), e(2, 1)],
            vec![e(3, 1), e(4, 0)],
            vec![e(4, 0), e(5, 1)],
            vec![e(5, 0)],
            vec![e(5, 1)],
            vec![],
        ],
        NodeProps::default(),
    )
    .unwrap();
    let vocab = RelationVocab::uniform(2);
    let seeds = [(0u32, 1.0f32), (1u32, 0.5f32), (2u32, 0.75f32)];
    let params = PropagationParams { max_depth: 4, min_intensity: 1e-9, depth_weights: None, schedule: None };

    let layered = propagate_layered(&g, &vocab, &seeds, Some(0), &params);
    let scalar = propagate(&g, &vocab, &seeds, Some(0), &params); // uniform weights

    for (&node, prof) in &layered.per_depth {
        let summed: f32 = prof.iter().sum();
        let s = *scalar.get(&node).unwrap_or(&0.0);
        assert!((summed - s).abs() < 1e-6, "node {node}: layered sum {summed} vs scalar {s}");
    }
    // And no scalar node is missing from the layered result.
    for (&node, &s) in &scalar {
        if s > 1e-9 {
            assert!(layered.per_depth.contains_key(&node), "scalar node {node} missing from layered");
        }
    }
}

#[test]
fn layered_multiseed_is_deterministic() {
    let e = |dst: NodeId, rel: RelationId| (dst, EdgeProps { attenuation: 0.1, relation: rel, is_portal: false });
    let g = Graph::from_adjacency(
        5,
        vec![vec![e(1, 0), e(2, 1)], vec![e(3, 0)], vec![e(3, 1), e(4, 0)], vec![e(4, 1)], vec![]],
        NodeProps::default(),
    )
    .unwrap();
    let vocab = RelationVocab::uniform(2);
    let seeds = [(0u32, 1.0f32), (2u32, 1.0f32)];
    let params = PropagationParams { max_depth: 4, min_intensity: 1e-9, depth_weights: None, schedule: None };

    let a = propagate_layered(&g, &vocab, &seeds, None, &params);
    let b = propagate_layered(&g, &vocab, &seeds, None, &params);
    assert_eq!(a.dominant_incoming, b.dominant_incoming);
    assert_eq!(a.per_depth.len(), b.per_depth.len());
    for (node, pa) in &a.per_depth {
        let pb = &b.per_depth[node];
        for (x, y) in pa.iter().zip(pb.iter()) {
            assert!((x - y).abs() < 1e-6, "node {node}: {x} vs {y}");
        }
    }
}
```

Confirm the test module already imports what these need. It uses `super::*` (brings `propagate`, `propagate_layered`, `PropagationParams`, `LayeredResult`) and `crate::graph::{...}`. If `Graph`/`EdgeProps`/`NodeProps`/`NodeId`/`RelationId` are not already in scope in the test module, add `use crate::graph::{Graph, EdgeProps, NodeProps, NodeId, RelationId};` and `use crate::relation::RelationVocab;` at the top of `mod tests`.

- [ ] **Step 2: Run the new tests against the CURRENT sequential code to verify they pass**

Run: `cargo test --lib propagation::tests::layered_multiseed -- --nocapture`
Expected: BOTH pass. (They characterize the correct behavior; the current sequential code already satisfies them. This proves the tests are valid before you change the implementation — the refactor must keep them green.)

- [ ] **Step 3: Extract the per-seed helper and parallelize**

Replace the entire body of `propagate_layered` (rgdb/src/propagation.rs, currently lines ~167-256) and add the private helper directly above it:

```rust
/// One seed's layered walk. Returns this seed's `per_depth` partial and its
/// `incoming` partial (node -> relation -> mass). Merged across seeds by
/// `propagate_layered`. Kept private; the parallel driver is the entry point.
fn propagate_single_layered(
    graph: &Graph,
    vocab: &RelationVocab,
    seed: NodeId,
    initial_mass: f32,
    query_relation: Option<RelationId>,
    params: &PropagationParams,
) -> (HashMap<NodeId, Vec<f32>>, HashMap<NodeId, HashMap<RelationId, f32>>) {
    let d_max = params.max_depth;
    let n = graph.num_nodes();
    let mut per_depth: HashMap<NodeId, Vec<f32>> = HashMap::new();
    let mut incoming: HashMap<NodeId, HashMap<RelationId, f32>> = HashMap::new();
    if (seed as usize) >= n || initial_mass < params.min_intensity {
        return (per_depth, incoming);
    }
    let mut denom_cache: HashMap<NodeId, f32> = HashMap::new();
    per_depth.entry(seed).or_insert_with(|| vec![0.0; d_max + 1])[0] += initial_mass;

    let mut frontier: HashMap<FrontierKey, f32> = HashMap::new();
    frontier.insert((seed, query_relation), initial_mass);

    for depth in 0..d_max {
        if frontier.is_empty() {
            break;
        }
        let mut next: HashMap<FrontierKey, f32> = HashMap::new();
        for (&(u, r_in), &mass) in frontier.iter() {
            if mass < params.min_intensity {
                continue;
            }
            let props = graph.node_props()[u as usize];
            let refl = props.reflection;
            if refl <= 0.0 {
                continue;
            }
            let rix = props.refraction_index;
            let denom = *denom_cache.entry(u).or_insert_with(|| {
                let mut s = 0.0f32;
                for (_v, ep) in graph.neighbors(u) {
                    s += (1.0 - ep.attenuation).max(0.0);
                }
                s
            });
            if denom <= 0.0 {
                continue;
            }
            for (v, ep) in graph.neighbors(u) {
                let base = (1.0 - ep.attenuation).max(0.0);
                if base <= 0.0 {
                    continue;
                }
                let p = base / denom;
                let sim_term = match params.schedule.as_deref() {
                    Some(s) if depth < s.len() => {
                        if ep.relation == s[depth] { 1.0 } else { SCHEDULE_FLOOR }
                    }
                    _ => {
                        let sim = match r_in {
                            Some(a) => vocab.similarity(a, ep.relation),
                            None => 1.0,
                        };
                        if rix == 1.0 { sim } else { sim.powf(rix) }
                    }
                };
                let transmitted = mass * refl * p * sim_term;
                if transmitted < params.min_intensity {
                    continue;
                }
                per_depth.entry(v).or_insert_with(|| vec![0.0; d_max + 1])[depth + 1] += transmitted;
                *incoming.entry(v).or_default().entry(ep.relation).or_insert(0.0) += transmitted;
                *next.entry((v, Some(ep.relation))).or_insert(0.0) += transmitted;
            }
        }
        frontier = next;
    }
    (per_depth, incoming)
}

pub fn propagate_layered(
    graph: &Graph,
    vocab: &RelationVocab,
    seeds: &[(NodeId, f32)],
    query_relation: Option<RelationId>,
    params: &PropagationParams,
) -> LayeredResult {
    let d_max = params.max_depth;

    // Linear in seed mass (single-seed walks sum), so fan out over seeds and
    // merge the partial maps — mirrors `propagate`'s parallel reduce.
    let (per_depth, incoming) = seeds
        .par_iter()
        .map(|&(seed, mass)| propagate_single_layered(graph, vocab, seed, mass, query_relation, params))
        .reduce(
            || (HashMap::new(), HashMap::new()),
            |mut acc, part| {
                let (part_pd, part_in) = part;
                for (node, prof) in part_pd {
                    let e = acc.0.entry(node).or_insert_with(|| vec![0.0; d_max + 1]);
                    for (d, x) in prof.into_iter().enumerate() {
                        e[d] += x;
                    }
                }
                for (node, rels) in part_in {
                    let e = acc.1.entry(node).or_default();
                    for (r, m) in rels {
                        *e.entry(r).or_insert(0.0) += m;
                    }
                }
                acc
            },
        );

    let dominant_incoming = incoming
        .into_iter()
        .filter_map(|(node, rels)| {
            rels.into_iter()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(r, _)| (node, r))
        })
        .collect();

    LayeredResult { per_depth, dominant_incoming }
}
```

- [ ] **Step 4: Run the propagation tests**

Run: `cargo test --lib propagation`
Expected: ALL propagation tests pass — the two new multi-seed tests plus every existing one (schedule, depth-weight consistency, dominant-incoming). No behavior changed.

- [ ] **Step 5: Run the full crate test suite**

Run: `cargo test`
Expected: entire suite green (engine tests depend on `propagate_layered`; they must be unaffected).

- [ ] **Step 6: Re-run the benchmark and record before/after**

Run the same two commands from Task 1 Step 6. Append a section to `docs/benchmarks/scalability.md` with the parallel numbers and the multi-seed speedup:

```markdown
### After parallelization (rayon fan-out over seeds)

| nodes | multi(8) p50 — sequential | multi(8) p50 — parallel | speedup |
|------:|--------------------------:|------------------------:|--------:|
| 1,000,000 | … us | … us | …× |
| 10,000,000 | … us | … us | …× |

Single-seed latency is unchanged (no seed-level parallelism to exploit), as expected.

### Raw output (parallel)

```
<paste stdout>
```
```

(Fill with the real measured numbers. If the parallel multi-seed p50 is not lower, that is a legitimate finding — record it honestly and note the likely cause, e.g. seed count below the rayon threshold or a reached ball too small to amortize thread hand-off.)

- [ ] **Step 7: Commit**

```bash
git add rgdb/src/propagation.rs docs/benchmarks/scalability.md
git commit -m "feat(rgdb): parallelize propagate_layered over seeds (restore multi-seed fan-out)"
```

---

## Task 3: Persist depth-profile + reranker in save/load

**Files:**
- Modify: `rgdb/src/transitions.rs` (two `#[from]` variants on `TransitionError`)
- Modify: `rgdb/src/reranker.rs` (three accessors)
- Modify: `rgdb/src/engine.rs` (`save`, `load`, new `load_with_engine_config`; new tests)
- Modify: `rgdb-python/src/lib.rs` (`Engine.load` gains `reranker_enabled` kwarg)

**Interfaces:**
- Consumes: `DepthProfileStore::{save,load,max_depth}`, `Reranker::{save,load}`.
- Produces:
  - `RgdbEngine::load_with_engine_config(graph: Graph, path: &str, engine_cfg: EngineConfig) -> Result<Self, TransitionError>`
  - `Reranker::n_relations() -> usize`, `Reranker::max_depth() -> usize`, `Reranker::snapshot() -> (Vec<f32>, f32)`
  - `TransitionError::{DepthProfile, Reranker}` variants.

- [ ] **Step 1: Add the `#[from]` variants to `TransitionError`**

In `rgdb/src/transitions.rs`, extend the enum (after the `Corrupt` variant):

```rust
    #[error("corrupt snapshot: {0}")]
    Corrupt(String),
    #[error(transparent)]
    DepthProfile(#[from] crate::depth_profile::DepthProfileError),
    #[error(transparent)]
    Reranker(#[from] crate::reranker::RerankerError),
```

- [ ] **Step 2: Add the `Reranker` accessors**

In `rgdb/src/reranker.rs`, inside `impl Reranker` (next to `config`):

```rust
    pub fn n_relations(&self) -> usize { self.n_relations }
    pub fn max_depth(&self) -> usize { self.max_depth }
    /// Weights and bias, for save/load roundtrip assertions.
    pub fn snapshot(&self) -> (Vec<f32>, f32) { (self.w.clone(), self.b) }
```

- [ ] **Step 3: Write the failing engine tests**

Add to `#[cfg(test)] mod tests` in `rgdb/src/engine.rs` (reuse the existing `engine(n)` and `params()` helpers):

```rust
#[test]
fn save_load_roundtrip_preserves_reranker_and_profile() {
    let ea = (1u32, EdgeProps { attenuation: 0.0, relation: 0, is_portal: false });
    let eb = (2u32, EdgeProps { attenuation: 0.0, relation: 1, is_portal: false });
    let g = Graph::from_adjacency(3, vec![vec![ea], vec![eb], vec![]], NodeProps::default()).unwrap();
    let prior = RelationVocab::with_names_uniform(vec!["A".into(), "B".into()]);
    let cfg = EngineConfig { depth_profile_learning: true, reranker_enabled: true, ..EngineConfig::default() };
    let e = RgdbEngine::with_engine_config(
        g, prior, TransitionConfig { rebuild_every_n: 0, ..TransitionConfig::default() }, cfg.clone(),
    );
    let p = PropagationParams { max_depth: 4, min_intensity: 0.0, depth_weights: None, schedule: Some(vec![0, 1]) };
    for _ in 0..20 {
        let r = e.query(&[(0, 1.0)], Some(0), Some(2), &p);
        e.record_feedback(r.query_id, 2, 1.0).unwrap();
    }
    let counts_before = e.counts_snapshot();
    let w_before: Vec<Vec<f32>> =
        (1..=4).map(|k| e.depth_profile.lock().unwrap().weights_for(k).as_slice().to_vec()).collect();
    let rr_before = e.reranker.lock().unwrap().snapshot();

    let path = "test_engine_roundtrip_full.transitions";
    e.save(path).unwrap();

    let ea2 = (1u32, EdgeProps { attenuation: 0.0, relation: 0, is_portal: false });
    let eb2 = (2u32, EdgeProps { attenuation: 0.0, relation: 1, is_portal: false });
    let g2 = Graph::from_adjacency(3, vec![vec![ea2], vec![eb2], vec![]], NodeProps::default()).unwrap();
    let e2 = RgdbEngine::load_with_engine_config(g2, path, cfg).unwrap();

    assert_eq!(e2.counts_snapshot(), counts_before);
    let w_after: Vec<Vec<f32>> =
        (1..=4).map(|k| e2.depth_profile.lock().unwrap().weights_for(k).as_slice().to_vec()).collect();
    assert_eq!(w_after, w_before, "depth-profile weights must survive save/load");
    assert_eq!(e2.reranker.lock().unwrap().snapshot(), rr_before, "reranker weights must survive save/load");

    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_file(format!("{path}.depthprofile"));
    let _ = std::fs::remove_file(format!("{path}.reranker"));
}

#[test]
fn load_without_sidecars_uses_fresh_defaults() {
    let e = engine(0);
    let r = e.query(&[(0, 1.0)], Some(0), None, &params());
    e.record_feedback(r.query_id, 2, 1.0).unwrap();
    let path = "test_engine_no_sidecars.transitions";
    e.save(path).unwrap();
    std::fs::remove_file(format!("{path}.depthprofile")).unwrap();
    std::fs::remove_file(format!("{path}.reranker")).unwrap();

    let ea = (1u32, EdgeProps { attenuation: 0.0, relation: 0, is_portal: false });
    let eb = (2u32, EdgeProps { attenuation: 0.0, relation: 1, is_portal: false });
    let g = Graph::from_adjacency(3, vec![vec![ea], vec![eb], vec![]], NodeProps::default()).unwrap();
    let e2 = RgdbEngine::load(g, path).unwrap();

    // Absent sidecars => fresh (identity) reranker: all-zero weights, zero bias.
    let fresh = Reranker::new(2, 4, RerankerConfig::default()).snapshot();
    assert_eq!(e2.reranker.lock().unwrap().snapshot(), fresh);
    let _ = std::fs::remove_file(path);
}

#[test]
fn load_errors_on_shape_incompatible_reranker() {
    let e = engine(0); // vocab has 2 relations
    let path = "test_engine_shape_mismatch.transitions";
    e.save(path).unwrap();
    // Overwrite the reranker sidecar with a different relation count.
    Reranker::new(5, 4, RerankerConfig::default())
        .save(&format!("{path}.reranker"))
        .unwrap();

    let ea = (1u32, EdgeProps { attenuation: 0.0, relation: 0, is_portal: false });
    let eb = (2u32, EdgeProps { attenuation: 0.0, relation: 1, is_portal: false });
    let g = Graph::from_adjacency(3, vec![vec![ea], vec![eb], vec![]], NodeProps::default()).unwrap();
    let err = RgdbEngine::load(g, path).unwrap_err();
    assert!(matches!(err, TransitionError::Corrupt(_)), "expected Corrupt, got {err:?}");

    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_file(format!("{path}.depthprofile"));
    let _ = std::fs::remove_file(format!("{path}.reranker"));
}
```

Confirm `Reranker` and `RerankerConfig` are in scope in the test module. engine.rs already has `use crate::reranker::{Reranker, RerankerConfig};` at the top, and `mod tests` uses `use super::*;`, so they are available.

- [ ] **Step 4: Run the tests to verify they fail**

Run: `cargo test --lib engine::tests::save_load_roundtrip_preserves_reranker_and_profile`
Expected: FAIL to COMPILE — `load_with_engine_config` and `Reranker::snapshot` do not exist yet. (The other two new tests also reference them.)

- [ ] **Step 5: Wire the engine save/load**

In `rgdb/src/engine.rs`, replace the existing `load` (lines ~137-151) and `save` (lines ~347-349) with:

```rust
    /// Restore learned state from sidecars, validating relation coverage.
    /// The returned engine uses `EngineConfig::default()`; use
    /// `load_with_engine_config` to resume a trained engine with its flags on.
    pub fn load(graph: Graph, path: &str) -> Result<Self, TransitionError> {
        Self::load_with_engine_config(graph, path, EngineConfig::default())
    }

    /// As `load`, but with a caller-supplied `EngineConfig`. Restores the
    /// transition store (required) plus the depth-profile and reranker sidecars.
    /// Sidecar contract: **absent => keep the fresh default** (backward compat
    /// with old single-file saves); **present => must load and match** the
    /// graph's relation count and `max_depth = 4`, else `Corrupt`.
    pub fn load_with_engine_config(
        graph: Graph,
        path: &str,
        engine_cfg: EngineConfig,
    ) -> Result<Self, TransitionError> {
        let store = TransitionStore::load(path)?;
        if let Some(graph_max) = graph.edge_props().iter().map(|e| e.relation as usize).max() {
            if store.len() <= graph_max {
                return Err(TransitionError::RelationCoverage { store_len: store.len(), graph_max });
            }
        }
        let vocab = store.derive_vocab();
        let engine = Self::assemble(graph, store, vocab, engine_cfg);
        let n_relations = engine.vocab().names().len();

        let dp_path = format!("{path}.depthprofile");
        if std::path::Path::new(&dp_path).exists() {
            let dp = DepthProfileStore::load(&dp_path)?;
            if dp.max_depth() != 4 {
                return Err(TransitionError::Corrupt(format!(
                    "depth-profile sidecar max_depth={} but engine uses 4",
                    dp.max_depth()
                )));
            }
            *engine.depth_profile.lock().unwrap() = dp;
        }

        let rr_path = format!("{path}.reranker");
        if std::path::Path::new(&rr_path).exists() {
            let rr = Reranker::load(&rr_path)?;
            if rr.n_relations() != n_relations || rr.max_depth() != 4 {
                return Err(TransitionError::Corrupt(format!(
                    "reranker sidecar shape (n_relations={}, max_depth={}) mismatches engine \
                     (n_relations={n_relations}, max_depth=4)",
                    rr.n_relations(),
                    rr.max_depth()
                )));
            }
            *engine.reranker.lock().unwrap() = rr;
        }
        Ok(engine)
    }
```

and

```rust
    pub fn save(&self, path: &str) -> Result<(), TransitionError> {
        self.store.lock().unwrap().save(path)?;
        self.depth_profile.lock().unwrap().save(&format!("{path}.depthprofile"))?;
        self.reranker.lock().unwrap().save(&format!("{path}.reranker"))?;
        Ok(())
    }
```

`DepthProfileStore` is already imported (engine.rs:13); `Reranker` is already imported (engine.rs:18).

- [ ] **Step 6: Run the engine tests**

Run: `cargo test --lib engine`
Expected: all engine tests pass, including the three new ones and the existing `save_load_roundtrip_preserves_learning`.

- [ ] **Step 7: Mirror the load config in the Python binding**

In `rgdb-python/src/lib.rs`, replace the `Engine.load` staticmethod (lines ~140-145) with:

```rust
    #[staticmethod]
    #[pyo3(signature = (graph, path, reranker_enabled=false))]
    fn load(graph: &PyGraph, path: &str, reranker_enabled: bool) -> PyResult<Self> {
        let ecfg = EngineConfig { reranker_enabled, ..EngineConfig::default() };
        RgdbEngine::load_with_engine_config(graph.inner.clone(), path, ecfg)
            .map(|inner| PyEngine { inner })
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{e}")))
    }
```

`EngineConfig` is already imported at the top of the binding (`use rgdb::engine::{RgdbEngine, QueryId, EngineConfig};`).

- [ ] **Step 8: Verify the binding compiles**

Run: `cargo check --manifest-path rgdb-python/Cargo.toml`
Expected: compiles (uses `cargo check`, not `build`, so no Python link step is required). If the workspace resolves `rgdb-python` from the root, `cargo check -p rgdb-python` also works.

- [ ] **Step 9: Full suite + commit**

Run: `cargo test`
Expected: entire suite green.

```bash
git add rgdb/src/transitions.rs rgdb/src/reranker.rs rgdb/src/engine.rs rgdb-python/src/lib.rs
git commit -m "feat(rgdb): persist depth-profile + reranker in engine save/load"
```

---

## Self-Review

**1. Spec coverage:**
- Component 1 (parallelize `propagate_layered`) → Task 2. Equivalence-within-1e-6 + determinism tests → Task 2 Step 1. ✓
- Component 2 (persist depth-profile + reranker): sidecar paths + contract → Task 3 Step 5; `load_with_engine_config` → Step 5; `TransitionError` `#[from]` → Step 1; `Reranker` accessors → Step 2; Python mirror → Step 7; roundtrip + missing-sidecar + shape-mismatch tests → Step 3. ✓
- Component 3 (benchmark bin + analytic memory + rename + results doc) → Task 1. ✓
- Global constraints (no behavior change, max_depth=4, flags off by default, stable `save`/`load` return type, no new deps, determinism) → enforced across tasks. ✓

**2. Placeholder scan:** No "TBD"/"handle edge cases". The `<…>` fields in `scalability.md` are runtime-measured data the plan cannot know ahead of time, with explicit "paste actual stdout" instructions — not code placeholders.

**3. Type consistency:** `propagate_single_layered` return type matches the reduce merge and `LayeredResult` construction. `load_with_engine_config` signature matches the Python call site and the test call sites. `Reranker::{n_relations,max_depth,snapshot}` match their uses in `load_with_engine_config` and the tests. `TransitionError::Corrupt(_)` matches the shape-mismatch assertion. ✓

## Notes for the executor

- Task order is measure-first and the tasks are independent; do them 1 → 2 → 3.
- The benchmark's 10M-node run needs several GB of transient RAM (adjacency `Vec<Vec<_>>` before CSR). If it OOMs, drop to the largest `--nodes` that fits and record that size — the deliverable is real numbers plus the 1M row, not a specific 10M figure.
- Do not add a `[[bin]]` entry for `benchmark_scale` — `src/bin/*.rs` is auto-discovered, and an explicit entry would collide.
