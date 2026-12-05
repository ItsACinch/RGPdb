# RGDB at QoreBrain's dg1 scale (2026-12-05)

QoreBrain (`qore-brain`) builds one RGDB engine per dealer group through the C API (`rgdb-capi`,
`rgdb_engine_new`). Its largest group, dg1, gives the biggest graph RGDB has been fed so far:

| | dg1 |
|---|---|
| Nodes | 60.5 M |
| Directed edges (both directions of 89.6 M links) | 179 M |
| Engine build, first `/related` request | 46 s |
| Engine resident after the build | 3.2 GB (`rgdb_engine_heap_bytes`) |
| Process peak during the build | **23 GB** working set (4.2 GB before it) |
| Query after the build | 74 ms |

The peak is the problem: a 16 GB host dies on the first related-records request.

## Why the peak is 23 GB

The edge list exists in four forms at once:

1. QoreBrain's `Graph::engine()` collects per-node `Vec<Vec<(u32, u16, f32)>>`. With 60.5 M nodes,
   the `Vec` headers alone are 1.45 GB, and each node's list over-allocates as it grows.
2. QoreBrain flattens that into a `Vec<Edge>` for the C API: 179 M × 16 B ≈ 2.9 GB, while copy 1
   is still alive.
3. `rgdb_engine_new` groups the flat edges back into per-node `Vec<Vec<(u32, EdgeProps)>>`.
4. `Graph::from_adjacency` builds the CSR graph (`row_ptr`, `col_idx`, `edge_props`): the 3.2 GB
   that stays resident.

## Recommendations

1. **`Graph::from_edges(num_nodes, &[Edge], NodeProps)`: build the CSR graph from a flat list.**
   Count each node's out-degree, prefix-sum into `row_ptr`, then make one pass that writes `col_idx` and
   `edge_props` at a per-node cursor. Keeping edges in input order within each node preserves today's
   traversal order. No per-node `Vec`s, and the peak is the input plus the CSR graph. Keep
   `from_adjacency` as a thin wrapper that flattens and calls it.
2. **The C API calls `from_edges` directly** on the caller's `rgdb_edge_t` array, without the per-node
   copy in step 3. QoreBrain then passes a flat list it builds in one pass (dropping step 1). Expected
   peak on dg1: about 4.2 GB base + 2.9 GB edges + 3.2 GB CSR ≈ 10 GB, down from 23 GB.
3. **`row_ptr: Vec<u32>`.** `MAX_EDGES` is 1e9, which is under 2^32, so `u32` offsets are enough. That
   saves 4 bytes per node, 240 MB at dg1. (`NodeId` is already `u32`.)
4. **Save the built engine.** A serialized CSR graph (or something `level_file`-shaped) that a service
   can load would let QoreBrain build the engine during the nightly snapshot instead of on a user's
   request. That removes the 46 s first-request wait and the request-time peak entirely.
5. **Measure with a counting allocator.** QoreBrain's `qorebrain-measure` wraps the system allocator in
   a `GlobalAlloc` that tracks live bytes, peak bytes and live allocations. On Windows, RSS drifted
   ±10 MB between identical runs, which hid changes of that size; the counter is exact. The same
   wrapper would make RGDB's benchmarks and the improvement loop comparable run to run.

## How it was measured

- dg1 export of 2026-12-05 (Parquet, 1.4 GB snapshot) on QoreBrain branch `perf/lean-graph`.
- RGDB through `vendor/rgdb` (the prebuilt `rgdb-capi`).
- Peak is the maximum `PeakWorkingSet64` of the server process, sampled every 2 s around the first
  `POST /dg1/related`.
- Resident sizes come from `/stats` `graph_parts` (adjacency 1,367 MB, engine 3,206 MB).
