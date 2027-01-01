//! Stable C ABI over the RGDB engine. Header: `include/rgdb.h` (keep the two in step and bump
//! `RGDB_ABI_VERSION` on any change to a signature or struct layout).
//!
//! Conventions: functions that can fail return NULL / a non-zero status and set a thread-local
//! message read with `rgdb_last_error`. Panics never cross the boundary.
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

use rgdb_core::depth_weights::DepthWeights;
use rgdb_core::engine::{EngineConfig, RgdbEngine};
use rgdb_core::graph::{EdgeProps, Graph, NodeProps};
use rgdb_core::propagation::PropagationParams;
use rgdb_core::relation::RelationVocab;
use rgdb_core::transitions::TransitionConfig;

pub const RGDB_ABI_VERSION: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RgdbEdge {
    pub src: u32,
    pub dst: u32,
    pub attenuation: f32,
    pub relation: u16,
    pub is_portal: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RgdbScored {
    pub node: u32,
    pub score: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RgdbTransitionConfig {
    pub prior_strength: f32,
    pub floor: f32,
    pub decay: f32,
    pub rebuild_every_n: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RgdbQueryParams {
    pub max_depth: u32,
    pub min_intensity: f32,
    /// NULL / 0 = uniform. Otherwise exactly `max_depth + 1` weights.
    pub depth_weights: *const f32,
    pub n_depth_weights: usize,
    /// Non-zero: ignore transparent nodes for this query (`rgdb_engine_set_transparency`).
    pub opaque: u8,
}

/// Opaque to C.
pub struct RgdbHandle {
    engine: RgdbEngine,
    heap_bytes: usize,
}

const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<RgdbEngine>(); // the header promises a handle may be moved and shared across threads
};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: impl Into<String>) {
    let s = CString::new(msg.into().replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = s);
}

/// Runs `f`, turning an `Err` or a panic into `fail` plus a last-error message.
fn guard<T>(fail: T, f: impl FnOnce() -> Result<T, String>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(m)) => {
            set_error(m);
            fail
        }
        Err(p) => {
            let m = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned());
            set_error(format!("panic in rgdb: {}", m.unwrap_or_else(|| "unknown".into())));
            fail
        }
    }
}

/// `ptr` may be NULL only when `len` is 0.
unsafe fn slice<'a, T>(ptr: *const T, len: usize, what: &str) -> Result<&'a [T], String> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(format!("{what} is NULL with length {len}"));
    }
    Ok(std::slice::from_raw_parts(ptr, len))
}

#[no_mangle]
pub extern "C" fn rgdb_abi_version() -> u32 {
    RGDB_ABI_VERSION
}

/// Message for the last failure on this thread; valid until the next rgdb call on this thread.
#[no_mangle]
pub extern "C" fn rgdb_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Builds an engine. Edges are directed; each node's out-edges keep the order given.
/// `similarity` is `n_relations * n_relations`, row-major. NULL on failure.
///
/// # Safety
/// Every pointer must be valid for its stated length; `relation_names` entries are NUL-terminated UTF-8.
#[no_mangle]
pub unsafe extern "C" fn rgdb_engine_new(
    n_nodes: u32,
    edges: *const RgdbEdge,
    n_edges: usize,
    relation_names: *const *const c_char,
    n_relations: usize,
    similarity: *const f32,
    cfg: *const RgdbTransitionConfig,
) -> *mut RgdbHandle {
    guard(std::ptr::null_mut(), || {
        let edges = slice(edges, n_edges, "edges")?;
        let names = slice(relation_names, n_relations, "relation_names")?;
        let sim = slice(similarity, n_relations * n_relations, "similarity")?;
        let cfg = cfg.as_ref().ok_or("cfg is NULL")?;
        let n = n_nodes as usize;
        for (i, e) in edges.iter().enumerate() {
            if e.src as usize >= n || e.dst as usize >= n {
                return Err(format!("edge {i}: node out of range ({} -> {}, n_nodes {n})", e.src, e.dst));
            }
            if e.relation as usize >= n_relations {
                return Err(format!("edge {i}: relation {} out of range (n_relations {n_relations})", e.relation));
            }
        }
        let names = names
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                if p.is_null() {
                    return Err(format!("relation_names[{i}] is NULL"));
                }
                CStr::from_ptr(p).to_str().map(str::to_string).map_err(|e| format!("relation_names[{i}]: {e}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Straight into CSR from the caller's array: no per-node copy of the edges.
        let edge = |e: &RgdbEdge| (e.src, e.dst, EdgeProps { attenuation: e.attenuation, relation: e.relation, is_portal: e.is_portal != 0 });
        let g = Graph::from_edges(n, edges, edge, NodeProps::default()).map_err(|e| format!("graph: {e}"))?;
        let vocab = RelationVocab::new(names, sim.to_vec()).map_err(|e| format!("relation vocab: {e}"))?;
        let tcfg = TransitionConfig {
            prior_strength: cfg.prior_strength,
            floor: cfg.floor,
            decay: cfg.decay,
            rebuild_every_n: cfg.rebuild_every_n,
        };
        // CSR estimate: row_ptr + per-edge (col_idx + props) + per-node (props + room id); the
        // transition store and query cache are not counted.
        let heap_bytes = (n + 1) * 8
            + n_edges * (4 + size_of::<EdgeProps>())
            + n * (size_of::<NodeProps>() + 4);
        let engine = RgdbEngine::with_engine_config(g, vocab, tcfg, EngineConfig { depth_profile_learning: true, ..EngineConfig::default() });
        Ok(Box::into_raw(Box::new(RgdbHandle { engine, heap_bytes })))
    })
}

/// # Safety
/// `h` is NULL or came from `rgdb_engine_new` and was not freed before.
#[no_mangle]
pub unsafe extern "C" fn rgdb_engine_free(h: *mut RgdbHandle) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// Make nodes transparent: node `i` keeps the share `1 - transparency[i]` of the light that reaches it
/// and hands the rest straight on to its neighbours within the same hop, so a fully transparent node
/// costs no hop and is never an answer (a link row between two things that matter, for example).
/// `n` must be the engine's node count; values are clamped to [0,1]; all zeros (or `n` 0) clears it.
/// A query with `opaque` set ignores it. Returns 0 on success.
///
/// # Safety
/// `h` is a live handle that no other thread is using (call this before sharing it);
/// `transparency` valid for `n`.
#[no_mangle]
pub unsafe extern "C" fn rgdb_engine_set_transparency(h: *mut RgdbHandle, transparency: *const f32, n: usize) -> i32 {
    guard(1, || {
        let h = h.as_mut().ok_or("engine is NULL")?;
        let nodes = h.engine.graph().num_nodes();
        let t = if n == 0 { vec![0.0; nodes] } else { slice(transparency, n, "transparency")?.to_vec() };
        let was = h.engine.graph().has_transparency();
        h.engine.graph_mut().set_transparency(t).map_err(|e| format!("transparency: {e}"))?;
        let now = h.engine.graph().has_transparency();
        h.heap_bytes = h.heap_bytes + if now { nodes * 4 } else { 0 } - if was { nodes * 4 } else { 0 };
        Ok(0)
    })
}

/// Estimated heap owned by the engine's graph, in bytes.
///
/// # Safety
/// `h` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn rgdb_engine_heap_bytes(h: *const RgdbHandle) -> usize {
    h.as_ref().map_or(0, |h| h.heap_bytes)
}

/// Every reached node with its score, unsorted. On success (0) release `*out` with `rgdb_scored_free`.
///
/// # Safety
/// `seeds` valid for `n_seeds`; `params`, `out`, `out_len` non-NULL and valid.
#[no_mangle]
pub unsafe extern "C" fn rgdb_engine_query(
    h: *const RgdbHandle,
    seeds: *const RgdbScored,
    n_seeds: usize,
    params: *const RgdbQueryParams,
    out: *mut *mut RgdbScored,
    out_len: *mut usize,
) -> i32 {
    guard(1, || query(h, seeds, n_seeds, params, None, None, out, out_len, std::ptr::null_mut()))
}

/// As `rgdb_engine_query`, plus a hop hint and a query id for `rgdb_engine_feedback`. With
/// `depth_weights` empty, the hint selects the depth weighting learned for that hop count
/// (cold start: score only arrivals at that depth). `out_query_id` may be NULL.
///
/// # Safety
/// As `rgdb_engine_query`; `out_query_id` NULL or valid.
#[no_mangle]
pub unsafe extern "C" fn rgdb_engine_query_hinted(
    h: *const RgdbHandle,
    seeds: *const RgdbScored,
    n_seeds: usize,
    params: *const RgdbQueryParams,
    hop_hint: u32,
    out: *mut *mut RgdbScored,
    out_len: *mut usize,
    out_query_id: *mut u64,
) -> i32 {
    guard(1, || query(h, seeds, n_seeds, params, Some(hop_hint as usize), None, out, out_len, out_query_id))
}

/// As `rgdb_engine_query_hinted`, with a depth-profile class chosen by the caller (for example its
/// seed table). Question shapes that share a hop count but answer at different depths then learn their
/// own weighting; a class with little feedback uses the weighting shared by all queries.
///
/// # Safety
/// As `rgdb_engine_query_hinted`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgdb_engine_query_hinted_class(
    h: *const RgdbHandle,
    seeds: *const RgdbScored,
    n_seeds: usize,
    params: *const RgdbQueryParams,
    hop_hint: u32,
    profile_class: u32,
    out: *mut *mut RgdbScored,
    out_len: *mut usize,
    out_query_id: *mut u64,
) -> i32 {
    guard(1, || query(h, seeds, n_seeds, params, Some(hop_hint as usize), Some(profile_class), out, out_len, out_query_id))
}

/// Report that `target` was a good (`signal` > 0) or wrong (< 0) answer to query `query_id`;
/// the engine learns relation transitions and per-hop depth weighting from it. Returns 0 on success.
///
/// # Safety
/// `h` non-NULL and valid.
#[no_mangle]
pub unsafe extern "C" fn rgdb_engine_feedback(h: *const RgdbHandle, query_id: u64, target: u32, signal: f32) -> i32 {
    guard(1, || {
        let h = h.as_ref().ok_or("engine is NULL")?;
        h.engine.record_feedback(query_id, target, signal).map_err(|e| format!("feedback: {e}"))?;
        Ok(0)
    })
}

/// `path` as a Rust string; errors name the argument.
unsafe fn path_arg<'a>(path: *const c_char) -> Result<&'a str, String> {
    if path.is_null() {
        return Err("path is NULL".into());
    }
    CStr::from_ptr(path).to_str().map_err(|e| format!("path: {e}"))
}

/// Write the engine's learned state (relation transitions, per-hop depth weighting, reranker) to
/// `path` and the `path.depthprofile` / `path.reranker` sidecars. The graph is not saved. Returns 0 on success.
///
/// # Safety
/// `h` a live handle; `path` NUL-terminated UTF-8.
#[no_mangle]
pub unsafe extern "C" fn rgdb_engine_save(h: *const RgdbHandle, path: *const c_char) -> i32 {
    guard(1, || {
        let h = h.as_ref().ok_or("engine is NULL")?;
        h.engine.save(path_arg(path)?).map_err(|e| format!("save: {e}"))?;
        Ok(0)
    })
}

/// Replace the engine's learned state with what `rgdb_engine_save` wrote to `path`. The saved
/// relation names must equal the engine's, in order; the graph may differ (e.g. rebuilt from newer
/// data). The relation similarity is rebuilt from the saved
/// counts at once, as on load, rather than at the next `rebuild_every_n`. Feedback on queries made before the restore is refused afterwards. On failure the
/// engine is unchanged. Returns 0 on success.
///
/// # Safety
/// `h` a live handle; `path` NUL-terminated UTF-8.
#[no_mangle]
pub unsafe extern "C" fn rgdb_engine_restore(h: *const RgdbHandle, path: *const c_char) -> i32 {
    guard(1, || {
        let h = h.as_ref().ok_or("engine is NULL")?;
        h.engine.restore_learned(path_arg(path)?).map_err(|e| format!("restore: {e}"))?;
        Ok(0)
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn query(
    h: *const RgdbHandle,
    seeds: *const RgdbScored,
    n_seeds: usize,
    params: *const RgdbQueryParams,
    hop_hint: Option<usize>,
    profile_class: Option<u32>,
    out: *mut *mut RgdbScored,
    out_len: *mut usize,
    out_query_id: *mut u64,
) -> Result<i32, String> {
    let h = h.as_ref().ok_or("engine is NULL")?;
    let p = params.as_ref().ok_or("params is NULL")?;
    if out.is_null() || out_len.is_null() {
        return Err("out / out_len is NULL".into());
    }
    let n_nodes = h.engine.graph().num_nodes();
    let seeds: Vec<(u32, f32)> = slice(seeds, n_seeds, "seeds")?.iter().map(|s| (s.node, s.score)).collect();
    if let Some(&(bad, _)) = seeds.iter().find(|s| s.0 as usize >= n_nodes) {
        return Err(format!("seed node {bad} out of range (n_nodes {n_nodes})"));
    }
    let max_depth = p.max_depth as usize;
    // The engine's learned depth profile covers depths 0..=4; at any other max_depth a hint
    // would silently fall back to uniform weighting, so refuse it.
    if hop_hint.is_some() && max_depth != 4 {
        return Err(format!("hinted queries need max_depth 4 (got {max_depth})"));
    }
    if hop_hint.is_some_and(|k| k > max_depth) {
        return Err(format!("hop_hint above max_depth {max_depth}"));
    }
    let dw = slice(p.depth_weights, p.n_depth_weights, "depth_weights")?;
    let depth_weights = if dw.is_empty() {
        None
    } else {
        Some(DepthWeights::from_vec(dw.to_vec(), max_depth).map_err(|e| format!("depth_weights: {e}"))?)
    };
    let params = PropagationParams { max_depth, min_intensity: p.min_intensity, depth_weights, schedule: None, opaque: p.opaque != 0 };
    let res = h.engine.query_classed(&seeds, None, hop_hint, profile_class, &params);
    let ranked: Box<[RgdbScored]> = res.ranked.into_iter().map(|(node, score)| RgdbScored { node, score }).collect();
    *out_len = ranked.len();
    *out = Box::into_raw(ranked) as *mut RgdbScored;
    if !out_query_id.is_null() {
        *out_query_id = res.query_id;
    }
    Ok(0)
}

/// # Safety
/// `p` / `len` are exactly what `rgdb_engine_query` returned, not freed before.
#[no_mangle]
pub unsafe extern "C" fn rgdb_scored_free(p: *mut RgdbScored, len: usize) {
    if !p.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, len)));
    }
}
