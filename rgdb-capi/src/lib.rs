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

pub const RGDB_ABI_VERSION: u32 = 1;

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
        let mut adj: Vec<Vec<(u32, EdgeProps)>> = vec![Vec::new(); n];
        for (i, e) in edges.iter().enumerate() {
            if e.src as usize >= n || e.dst as usize >= n {
                return Err(format!("edge {i}: node out of range ({} -> {}, n_nodes {n})", e.src, e.dst));
            }
            if e.relation as usize >= n_relations {
                return Err(format!("edge {i}: relation {} out of range (n_relations {n_relations})", e.relation));
            }
            adj[e.src as usize].push((e.dst, EdgeProps { attenuation: e.attenuation, relation: e.relation, is_portal: e.is_portal != 0 }));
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
        let g = Graph::from_adjacency(n, adj, NodeProps::default()).map_err(|e| format!("graph: {e}"))?;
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
        let engine = RgdbEngine::with_engine_config(g, vocab, tcfg, EngineConfig::default());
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

/// Estimated heap owned by the engine's graph, in bytes.
///
/// # Safety
/// `h` is a live handle.
#[no_mangle]
pub unsafe extern "C" fn rgdb_engine_heap_bytes(h: *const RgdbHandle) -> usize {
    h.as_ref().map_or(0, |h| h.heap_bytes)
}

/// Propagates from `seeds` and returns every reached node with its score, in engine order (not sorted).
/// On success `*out` / `*out_len` hold an array to release with `rgdb_scored_free`; returns 0. Non-zero on failure.
///
/// # Safety
/// `h` is a live handle; pointers are valid for their stated lengths; `out` and `out_len` are writable.
#[no_mangle]
pub unsafe extern "C" fn rgdb_engine_query(
    h: *const RgdbHandle,
    seeds: *const RgdbScored,
    n_seeds: usize,
    params: *const RgdbQueryParams,
    out: *mut *mut RgdbScored,
    out_len: *mut usize,
) -> i32 {
    guard(1, || {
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
        let dw = slice(p.depth_weights, p.n_depth_weights, "depth_weights")?;
        let depth_weights = if dw.is_empty() {
            None
        } else {
            Some(DepthWeights::from_vec(dw.to_vec(), max_depth).map_err(|e| format!("depth_weights: {e}"))?)
        };
        let params = PropagationParams { max_depth, min_intensity: p.min_intensity, depth_weights, schedule: None };
        let ranked: Box<[RgdbScored]> = h
            .engine
            .query(&seeds, None, None, &params)
            .ranked
            .into_iter()
            .map(|(node, score)| RgdbScored { node, score })
            .collect();
        *out_len = ranked.len();
        *out = Box::into_raw(ranked) as *mut RgdbScored;
        Ok(0)
    })
}

/// # Safety
/// `p` / `len` are exactly what `rgdb_engine_query` returned, not freed before.
#[no_mangle]
pub unsafe extern "C" fn rgdb_scored_free(p: *mut RgdbScored, len: usize) {
    if !p.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, len)));
    }
}
