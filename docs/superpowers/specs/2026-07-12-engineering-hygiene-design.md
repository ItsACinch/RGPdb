# RGDB Follow-up #4: Engineering Hygiene — Design

**Status:** Approved (2026-07-12). Branch `feature/rgdb-self-learning-loop`. Nothing merged or pushed.

**Goal:** Close the three engineering-hygiene items left after the schedule/reranker work: (1) restore the multi-seed parallelism that `query()` lost when the layered propagation pass became unconditional, (2) persist and restore the depth-profile and reranker learned state in `RgdbEngine::save`/`load`, and (3) add a large-graph (1M–10M node) latency + memory benchmark that answers the original scalability question.

**Architecture:** Three related changes, all in the `rgdb` crate (plus one 3-line mirror in the `rgdb-python` binding). Built measure-first: the benchmark lands first so it can measure the parallelism fix before and after.

**Tech stack:** Rust, `rayon` (already a dependency), `byteorder` (already used by the component save/load formats), `criterion` (existing dev-dependency, untouched except for a file rename).

## Global Constraints

- **No behavioral change to query results.** Component 1 must produce output equal (within `1e-6`) to the current sequential `propagate_layered`; it is the same linear sum over seeds, reordered. `query()` and `record_feedback` semantics are unchanged.
- **`max_depth` is fixed at 4** in the engine (`assemble` constructs `DepthProfileStore::new(4, …)` and `Reranker::new(n_relations, 4, …)`). Persistence validation uses this.
- **Reranker and depth-profile learning stay OFF by default** (`EngineConfig::default()`), unchanged. Persistence stores/restores their *state* regardless of the flags; the flags still gate whether that state is *applied*.
- **`save`/`load` keep returning `Result<_, TransitionError>`** so the Python binding (`rgdb-python/src/lib.rs:141,181`, which does `.map_err(|e| …format!("{e}"))`) keeps compiling. `TransitionError` is extended with `#[from]` variants rather than replaced.
- **No new runtime dependencies.** The benchmark reports memory analytically from CSR counts × `std::mem::size_of`, not via an allocator crate.
- **Determinism where it is observable:** the synthetic graph generator is a pure function of its arguments (reproducible memory and reached-set numbers). Latency numbers are inherently machine/run-specific and are recorded as a dated, machine-labeled snapshot.

---

## Component 1 — Parallelize `propagate_layered` over seeds

### Problem

`propagate()` (propagation.rs:42) fans out over seeds with `seeds.par_iter().map(propagate_single).reduce(...)`. `propagate_layered()` (propagation.rs:167) walks seeds **sequentially** in a `for &(seed, mass) in seeds` loop, accumulating into shared `per_depth` / `incoming` maps. Because `query()` now unconditionally calls `propagate_layered`, every multi-seed query lost the rayon fan-out. `record_feedback` reads `ctx.layered.per_depth` for a raw (unweighted) reachability check, so the layered result cannot simply be dropped — it must stay available, just be produced in parallel.

### Design

Extract the per-seed body of `propagate_layered` into a private helper:

```rust
fn propagate_single_layered(
    graph: &Graph,
    vocab: &RelationVocab,
    seed: NodeId,
    initial_mass: f32,
    query_relation: Option<RelationId>,
    params: &PropagationParams,
) -> (HashMap<NodeId, Vec<f32>>, HashMap<NodeId, HashMap<RelationId, f32>>)
```

It returns that one seed's `per_depth` partial and `incoming` partial (the `denom_cache` becomes seed-local, as it already is per-call). `propagate_layered` then becomes:

```rust
let (per_depth, incoming) = seeds
    .par_iter()
    .map(|&(seed, mass)| propagate_single_layered(graph, vocab, seed, mass, query_relation, params))
    .reduce(
        || (HashMap::new(), HashMap::new()),
        |mut acc, part| {
            // merge per_depth: elementwise-sum the Vec<f32> profiles
            // merge incoming: sum per-relation mass
            acc
        },
    );
```

`dominant_incoming` is computed **once** from the merged `incoming` map, exactly as today (unchanged code moved below the reduce). The seed-bounds/`min_intensity` guard that currently `continue`s the loop becomes an early `return (empty, empty)` in the helper.

Merge detail: for `per_depth`, entries have length `max_depth + 1`; sum by index. For `incoming`, sum the inner `HashMap<RelationId, f32>` per relation. Both merges are associative up to float rounding, matching `propagate()`'s existing `reduce`.

### Interfaces

- Produces: `propagate_layered` keeps its exact signature and `LayeredResult` shape. No consumer changes.

### Tests (propagation.rs)

- **`layered_parallel_matches_sequential`**: on a multi-seed graph (≥3 seeds), assert the new `propagate_layered` output equals a locally-inlined sequential reference within `1e-6` for every `per_depth` value, and that `dominant_incoming` matches exactly.
- **`layered_is_deterministic_across_runs`**: same seeds/params run twice produce equal `per_depth` (within `1e-6`) and identical `dominant_incoming`.
- Existing `propagation.rs` tests (schedule, depth-weight consistency, dominant-incoming) must still pass unchanged.

---

## Component 2 — Persist depth-profile + reranker in save/load

### Problem

`DepthProfileStore` and `Reranker` each already have atomic binary `save(path)`/`load(path)` (magic header, `.tmp` + rename). `RgdbEngine::save` only calls `self.store.save(path)`; `RgdbEngine::load` only restores the `TransitionStore` and rebuilds the profile/reranker fresh via `assemble`. Learned reranker/profile state is silently lost across save/load.

### Design

**Save** (`RgdbEngine::save(&self, path)`):
- `self.store.save(path)?` — transition store at `path` (unchanged).
- `self.depth_profile.lock().unwrap().save(&format!("{path}.depthprofile"))?`
- `self.reranker.lock().unwrap().save(&format!("{path}.reranker"))?`

Each component's own `save` is already atomic, so a mid-write crash leaves each sidecar either old or new, never torn.

**Load** — add:

```rust
pub fn load_with_engine_config(
    graph: Graph,
    path: &str,
    engine_cfg: EngineConfig,
) -> Result<Self, TransitionError>
```

and make `load(graph, path)` delegate with `EngineConfig::default()` (keeps the existing 2-arg signature the binding calls).

`load_with_engine_config`:
1. Load the transition store from `path` and run the existing relation-coverage check (unchanged).
2. Build the engine via `assemble(graph, store, vocab, engine_cfg)` (fresh profile/reranker).
3. **Sidecar restore, contract "absent ⇒ fresh, present ⇒ must load and match":**
   - `{path}.depthprofile`: if the file exists, load it; error on unreadable/corrupt, and error if its `max_depth != 4`. If absent, keep the fresh default.
   - `{path}.reranker`: if the file exists, load it; error on unreadable/corrupt, and error if `n_relations != vocab.names().len()` or `max_depth != 4`. If absent, keep the fresh default.
   - "Exists" is decided by `std::path::Path::new(&sidecar).exists()`. Absence is the backward-compat path for old single-file saves and is silent.

**Why `load_with_engine_config` is needed:** the restored reranker/profile state is only *applied* when `EngineConfig::reranker_enabled` / `depth_profile_learning` are true. A caller resuming a trained engine must pass the config it trained with; the plain `load` (default config, flags off) restores the state but leaves it inert, which is the correct default for the common "just reload the transition matrix" case.

**Error plumbing:** extend `TransitionError` with

```rust
#[error(transparent)] DepthProfile(#[from] DepthProfileError),
#[error(transparent)] Reranker(#[from] RerankerError),
```

so `?` works in `save`/`load` and the return type is unchanged. For the shape-mismatch errors (wrong `n_relations`/`max_depth`), reuse `TransitionError::Corrupt(String)` with a descriptive message (no new variant needed for those).

**Accessors:** add to `Reranker` — `pub fn n_relations(&self) -> usize` and `pub fn max_depth(&self) -> usize` (used by the load-time shape check, since those fields are private), and `pub fn snapshot(&self) -> (Vec<f32>, f32)` returning `(self.w.clone(), self.b)` for the roundtrip assertion. `DepthProfileStore::max_depth()` and `weights_for(hop)` already exist and are used directly for the profile's validation and comparison.

**Python binding mirror** (`rgdb-python/src/lib.rs`): extend the `Engine.load` staticmethod signature to `load(graph, path, reranker_enabled=False)`, routing to `RgdbEngine::load_with_engine_config(graph, path, EngineConfig { reranker_enabled, ..default() })`. This mirrors `new`'s existing `reranker_enabled` knob and makes the persisted reranker reachable from the eval harness. `depth_profile_learning` stays unexposed (default off), matching `new`.

### Tests (engine.rs)

- **`save_load_roundtrip_preserves_reranker_and_profile`**: build an engine with `EngineConfig { depth_profile_learning: true, reranker_enabled: true, .. }`; run queries with a `hop_hint` and `record_feedback` so both stores learn; snapshot `weights_for(1..=4)` and `Reranker::snapshot()`; `save`; `load_with_engine_config` with the same config; assert transition `counts_snapshot()` (existing behavior), `weights_for(k)` for each `k`, and the reranker snapshot all match.
- **`load_without_sidecars_uses_fresh_defaults`**: save an engine, delete the two sidecar files, `load` — succeeds, with a fresh (uniform) depth profile and an identity reranker snapshot (proves backward compat with old single-file saves).
- **`load_errors_on_shape_incompatible_reranker`**: save from an engine whose vocab has N relations, then `load` onto a graph/vocab with a different relation count — assert `Err(TransitionError::Corrupt(_))`.
- Existing `save_load_roundtrip_preserves_learning` stays green.

---

## Component 3 — Standalone scalability benchmark

### Problem

The only propagation benchmark is `benches/directional_luminance.rs` — misnamed after the removed angle-bin model (though already ported to the current API) and tiny (1000 nodes, single seed). There is no 1M–10M-node latency or memory measurement, which was the original scalability question.

### Design

**New `src/bin/benchmark_scale.rs`** — a plain binary (no feature gate, builds by default).

Pure, testable helpers (defined in the bin, tested via `#[cfg(test)]` in the same file):

```rust
/// Deterministic synthetic CSR graph: `nodes` nodes, each with `degree` out-edges.
/// Destination j of node u = (u.wrapping_mul(2654435761) + j*2246822519) % nodes,
/// skipped if it equals u (self-loop); relation = ((u + j) % relations) as u16.
/// No RNG dependency; identical output for identical arguments.
fn build_synthetic(nodes: usize, degree: usize, relations: usize) -> Graph;

/// Analytic CSR byte footprint from counts × std::mem::size_of.
/// row_ptr: (n+1)*size_of::<usize>(); col_idx: e*size_of::<NodeId>();
/// node_props: n*size_of::<NodeProps>(); edge_props: e*size_of::<EdgeProps>();
/// room_map: n*size_of::<RoomId>().
fn csr_memory_bytes(graph: &Graph) -> usize;
```

`main` parses simple `--flag value` args from `std::env::args` (no clap dependency):
`--nodes` (default 1_000_000), `--degree` (default 8), `--relations` (default 16), `--seeds` (multi-seed count, default 8), `--iters` (queries timed per configuration, default 50), `--max-depth` (default 4). It then, for the configured size:
1. Builds the graph (timed) and a uniform `RelationVocab`, constructs an `RgdbEngine`.
2. Prints node/edge counts, analytic memory (MB total and bytes/node), and `size_of` for `NodeProps`/`EdgeProps`.
3. Times **single-seed** `engine.query(&[(seed,1.0)], Some(0), None, &params)` over `iters` distinct seeds; reports mean / p50 / p95 latency and mean reached-set size (`ranked.len()`).
4. Times **multi-seed** `engine.query` with `--seeds` seeds over `iters` iterations; reports the same latency stats.

Latency stats are computed over the collected per-iteration `Duration`s (sort for p50/p95). A short warm-up query runs before timing.

**Documented run:** execute at 1M and 10M nodes (degree 8 ⇒ ~1.2 GB analytic at 10M — configurable down if RAM-constrained) and record the numbers in **`docs/benchmarks/scalability.md`**: a dated, machine-labeled table with build time, memory, and single/multi-seed latency, plus the before/after multi-seed latency columns from Component 1. The doc states explicitly that latency is a machine-specific snapshot while memory and graph structure are reproducible from the arguments.

**Bench file hygiene:** rename `benches/directional_luminance.rs` → `benches/propagation.rs` and update the `[[bench]]` name in `rgdb/Cargo.toml`. Content is already current; only the stale name changes.

### Tests (in `benchmark_scale.rs`, `#[cfg(test)]`)

- **`synthetic_graph_has_expected_shape`**: `build_synthetic(1000, 8, 16)` has 1000 nodes, ≤ `1000*8` edges (self-loops dropped), every edge relation `< 16`, and no edge `u -> u`.
- **`synthetic_graph_is_deterministic`**: two builds with identical arguments produce identical `num_edges`, `row_ptr`, and `col_idx`.
- **`csr_memory_matches_hand_calc`**: for a small graph, `csr_memory_bytes` equals the sum of the five terms computed independently from `num_nodes`/`num_edges` and `size_of`.

---

## Task order (measure-first)

1. **Benchmark bin + bench rename** → build, run at 1M/10M, capture the **baseline** (sequential-layered) numbers into `docs/benchmarks/scalability.md`.
2. **Parallelize `propagate_layered`** → re-run the benchmark, add the after column; the before/after multi-seed latency is the measured justification for the change.
3. **Save/load wiring** (engine + Python mirror).

Each task ends with an independently testable deliverable and its own tests green.

## Out of scope

- True peak-RSS measurement (would need an allocator crate); analytic CSR memory is the reported number.
- Exposing `depth_profile_learning` through the Python binding (stays default-off, matching `new`).
- Any change to propagation *math*, `credit`, or the vocab/transition model.
- GPU/CUDA and `llm` backends (still gated off).
