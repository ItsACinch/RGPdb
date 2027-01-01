# rgdb-capi: RGDB as a C library

A stable C ABI over the RGDB engine, so RGDB can be used from any language, or from Rust with any
compiler version, without sharing its source. You get one shared library (`rgdb.dll` /
`librgdb.so`) and one header (`include/rgdb.h`).

## What RGDB computes

You give RGDB a directed graph whose edges carry a **relation type** and an **attenuation**, plus a
**relation similarity** matrix. A query places mass on one or more **seed** nodes and propagates it:

- at each node, the outgoing mass is split across its edges in proportion to `1 − attenuation`;
- each hop multiplies by the node's damping factor and by `similarity(relation arrived on, relation
  leaving by)`, so paths that change relation type fade;
- contributions below `min_intensity` are pruned, and propagation stops at `max_depth` hops;
- a node's score is `Σ depth_weights[k] · mass arriving at hop k`.

The result is every reached node with its score: a ranked "what is related to this, and how strongly".

## Using it

```c
#include "rgdb.h"

RgdbEdge edges[] = {{0, 1, 0.0f, 0, 0}, {1, 0, 0.0f, 1, 0}, {1, 2, 0.0f, 0, 0}, {2, 1, 0.0f, 1, 0}};
const char *relations[] = {"a", "a^-1"};
float similarity[] = {1.0f, 0.3f, 0.3f, 1.0f};
RgdbTransitionConfig cfg = {10.0f, 0.05f, 1.0f, 64};
RgdbHandle *g = rgdb_engine_new(3, edges, 4, relations, 2, similarity, &cfg);

RgdbScored seed = {0, 1.0f}, *out; size_t n;
RgdbQueryParams p = {3, 1e-3f, NULL, 0};      /* uniform depth weights */
if (rgdb_engine_query(g, &seed, 1, &p, &out, &n) == 0) {
    rgdb_scored_free(out, n);
}
rgdb_engine_free(g);
```

`include/rgdb.h` is the reference: struct fields, ownership, error and thread rules. In short:

- call `rgdb_abi_version()` first;
- failures return NULL or non-zero, and `rgdb_last_error()` gives the reason;
- handles are thread-safe;
- panics never cross the boundary.

`tests/smoke.c` is a complete program.

Linking:

- **C/C++:** `-I rgdb-capi/include -L <lib dir> -lrgdb`. On Windows, link `rgdb.lib` (renamed from
  `rgdb.dll.lib`) and ship `rgdb.dll` beside the executable.
- **Rust:** declare the functions in an `extern "C"` block with `#[link(name = "rgdb")]` and point
  `cargo:rustc-link-search` at the library. QoreBrain's `crates/qorebrain/src/rgdb.rs` and `build.rs`
  are a working example.

## Building

```bash
cargo test -p rgdb-capi             # ABI tests: results match the Rust API exactly; errors don't panic
rgdb-capi/dist.sh [out-dir]         # Windows DLL + Linux x64/arm64 .so (glibc 2.34), smoke-tested on Amazon Linux 2023
```

`dist.sh` needs Docker. It writes `BUILD.txt` with the source revision, compiler and SHA-256 of
every artifact.

## Compatibility

`RGDB_ABI_VERSION` (header) and `RGDB_ABI_VERSION` (`src/lib.rs`) must change together whenever a
signature or a struct layout changes. Adding a new function doesn't require a bump; changing an
existing one does.

What the C API covers today: building an engine from edges, propagation queries with depth weights,
a heap estimate, hinted queries with feedback learning (optionally per depth-profile class, `rgdb_engine_query_hinted_class`), and saving/restoring the learned state into an
engine built from edges (`rgdb_engine_save` / `rgdb_engine_restore`). Relation schedules and RAG aren't exposed yet. Add
them here when an outside user needs them.

## Explaining a result and exploring the graph

- `rgdb_engine_explain` answers "why did this node rank": for each target it returns the strongest single
  typed path from a seed (seed, then relation and node per hop). It walks the same hop rule as a query and
  uses the engine's learned relation similarity. Pass a lower `min_intensity` than the query used: a query
  prunes on summed mass, a single path carries less.
- `rgdb_engine_aggregate` rolls the graph up to weighted pairs of the nodes you choose to draw (people,
  projects). Every other node is evidence for the pairs it links. The per-node weight array is where you
  apply visibility, a date window or your own weighting: a node with weight 0 does not exist for that call.
