//! Calls the exported functions exactly as a C caller would, and checks results match the Rust API.
use std::ffi::{CStr, CString};

use rgdb::*;
use rgdb_core::engine::{EngineConfig, RgdbEngine};
use rgdb_core::graph::{EdgeProps, Graph, NodeProps};
use rgdb_core::propagation::PropagationParams;
use rgdb_core::relation::RelationVocab;
use rgdb_core::transitions::TransitionConfig;

const CFG: RgdbTransitionConfig = RgdbTransitionConfig { prior_strength: 10.0, floor: 0.05, decay: 1.0, rebuild_every_n: 64 };

// 0 -a-> 1 -a-> 2, 0 -b-> 3, plus inverses (relations 1 and 3)
fn edges() -> Vec<RgdbEdge> {
    let e = |src, dst, relation, attenuation| RgdbEdge { src, dst, attenuation, relation, is_portal: 0 };
    vec![e(0, 1, 0, 0.0), e(1, 0, 1, 0.2), e(1, 2, 0, 0.0), e(2, 1, 1, 0.0), e(0, 3, 2, 0.1), e(3, 0, 3, 0.0)]
}

fn sim(k: usize) -> Vec<f32> {
    (0..k * k).map(|i| if i % (k + 1) == 0 { 1.0 } else { 0.3 }).collect()
}

fn new_engine(n_nodes: u32, edges: &[RgdbEdge], names: &[&str]) -> *mut RgdbHandle {
    let c: Vec<CString> = names.iter().map(|n| CString::new(*n).unwrap()).collect();
    let p: Vec<*const std::ffi::c_char> = c.iter().map(|s| s.as_ptr()).collect();
    let s = sim(names.len());
    unsafe { rgdb_engine_new(n_nodes, edges.as_ptr(), edges.len(), p.as_ptr(), p.len(), s.as_ptr(), &CFG) }
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(rgdb_last_error()) }.to_string_lossy().into_owned()
}

fn query(h: *const RgdbHandle, seed: u32, w: &[f32]) -> Result<Vec<RgdbScored>, String> {
    let seeds = [RgdbScored { node: seed, score: 1.0 }];
    let p = RgdbQueryParams { max_depth: 3, min_intensity: 1e-3, depth_weights: w.as_ptr(), n_depth_weights: w.len() };
    let (mut out, mut len) = (std::ptr::null_mut(), 0usize);
    if unsafe { rgdb_engine_query(h, seeds.as_ptr(), 1, &p, &mut out, &mut len) } != 0 {
        return Err(last_error());
    }
    let v = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
    unsafe { rgdb_scored_free(out, len) };
    Ok(v)
}

const NAMES: [&str; 4] = ["a", "a^-1", "b", "b^-1"];
const W: [f32; 4] = [0.25, 1.0, 1.0, 1.0];

#[test]
fn abi_version() {
    assert_eq!(rgdb_abi_version(), 1);
}

#[test]
fn query_matches_rust_api() {
    let es = edges();
    let h = new_engine(4, &es, &NAMES);
    assert!(!h.is_null(), "{}", last_error());
    let got = query(h, 0, &W).unwrap();

    let mut adj = vec![Vec::new(); 4];
    for e in &es {
        adj[e.src as usize].push((e.dst, EdgeProps { attenuation: e.attenuation, relation: e.relation, is_portal: false }));
    }
    let g = Graph::from_adjacency(4, adj, NodeProps::default()).unwrap();
    let vocab = RelationVocab::new(NAMES.iter().map(|s| s.to_string()).collect(), sim(4)).unwrap();
    let tcfg = TransitionConfig { prior_strength: 10.0, floor: 0.05, decay: 1.0, rebuild_every_n: 64 };
    let eng = RgdbEngine::with_engine_config(g, vocab, tcfg, EngineConfig::default());
    let params = PropagationParams {
        max_depth: 3,
        min_intensity: 1e-3,
        depth_weights: Some(rgdb_core::depth_weights::DepthWeights::from_vec(W.to_vec(), 3).unwrap()),
        schedule: None,
    };
    let want: Vec<RgdbScored> =
        eng.query(&[(0, 1.0)], None, None, &params).ranked.into_iter().map(|(node, score)| RgdbScored { node, score }).collect();
    assert_eq!(got, want);
    assert!(got.iter().any(|s| s.node == 2) && got.iter().any(|s| s.node == 3), "{got:?}");
    assert!(unsafe { rgdb_engine_heap_bytes(h) } > 0);
    unsafe { rgdb_engine_free(h) };
}

#[test]
fn errors_are_reported_not_panicked() {
    let mut es = edges();
    es[0].dst = 9;
    assert!(new_engine(4, &es, &NAMES).is_null());
    assert!(last_error().contains("out of range"), "{}", last_error());

    let h = new_engine(4, &edges(), &NAMES);
    assert!(query(h, 7, &W).unwrap_err().contains("seed node 7"));
    assert!(query(h, 0, &[1.0, 1.0]).unwrap_err().contains("depth_weights"));
    assert!(query(h, 0, &[]).is_ok(), "uniform weights when none given");
    let p = RgdbQueryParams { max_depth: 3, min_intensity: 1e-3, depth_weights: std::ptr::null(), n_depth_weights: 0 };
    assert_ne!(unsafe { rgdb_engine_query(h, std::ptr::null(), 0, &p, std::ptr::null_mut(), std::ptr::null_mut()) }, 0);
    unsafe { rgdb_engine_free(h) };
    unsafe { rgdb_engine_free(std::ptr::null_mut()) };
}

#[test]
fn hinted_query_learns_depth_from_feedback() {
    let es = edges();
    let h = new_engine(4, &es, &NAMES);
    let seeds = [RgdbScored { node: 0, score: 1.0 }];
    let p = RgdbQueryParams { max_depth: 4, min_intensity: 0.0, depth_weights: std::ptr::null(), n_depth_weights: 0 };
    let run = |hint: u32| {
        let (mut out, mut len, mut qid) = (std::ptr::null_mut(), 0usize, 0u64);
        assert_eq!(unsafe { rgdb_engine_query_hinted(h, seeds.as_ptr(), 1, &p, hint, &mut out, &mut len, &mut qid) }, 0, "{}", last_error());
        let v = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
        unsafe { rgdb_scored_free(out, len) };
        (v, qid)
    };
    let score = |v: &[RgdbScored], n: u32| v.iter().find(|s| s.node == n).map_or(0.0, |s| s.score);
    // Cold start, hint 2: only depth-2 arrivals score, so node 1 (depth 1) scores 0.
    let (v, _) = run(2);
    assert_eq!(score(&v, 1), 0.0);
    // Feedback says depth-2 questions are answered at node 1 (depth 1); learning shifts weight there.
    for _ in 0..50 {
        let (_, qid) = run(2);
        assert_eq!(unsafe { rgdb_engine_feedback(h, qid, 1, 1.0) }, 0, "{}", last_error());
    }
    let (v, _) = run(2);
    assert!(score(&v, 1) > 0.0, "depth weighting did not learn: {v:?}");
    assert_ne!(unsafe { rgdb_engine_feedback(h, 999_999, 1, 1.0) }, 0);
    let p3 = RgdbQueryParams { max_depth: 3, ..p };
    let (mut out, mut len) = (std::ptr::null_mut(), 0usize);
    assert_ne!(unsafe { rgdb_engine_query_hinted(h, seeds.as_ptr(), 1, &p3, 2, &mut out, &mut len, std::ptr::null_mut()) }, 0);
    unsafe { rgdb_engine_free(h) };
}

#[test]
fn learned_state_survives_save_and_restore() {
    let es = edges();
    let seeds = [RgdbScored { node: 0, score: 1.0 }];
    let p = RgdbQueryParams { max_depth: 4, min_intensity: 0.0, depth_weights: std::ptr::null(), n_depth_weights: 0 };
    let run = |h: *const RgdbHandle| {
        let (mut out, mut len, mut qid) = (std::ptr::null_mut(), 0usize, 0u64);
        assert_eq!(unsafe { rgdb_engine_query_hinted(h, seeds.as_ptr(), 1, &p, 2, &mut out, &mut len, &mut qid) }, 0, "{}", last_error());
        let mut v = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
        unsafe { rgdb_scored_free(out, len) };
        v.sort_by_key(|s| s.node);
        (v.iter().map(|s| (s.node, s.score)).collect::<Vec<_>>(), qid)
    };
    let trained = new_engine(4, &es, &NAMES);
    for _ in 0..50 {
        let (_, qid) = run(trained);
        assert_eq!(unsafe { rgdb_engine_feedback(trained, qid, 1, 1.0) }, 0, "{}", last_error());
    }
    let dir = std::env::temp_dir().join(format!("rgdb-capi-restore-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = CString::new(dir.join("dg.transitions").to_str().unwrap()).unwrap();
    assert_eq!(unsafe { rgdb_engine_save(trained, path.as_ptr()) }, 0, "{}", last_error());

    let fresh = new_engine(4, &es, &NAMES);
    assert_ne!(run(fresh).0, run(trained).0, "precondition: a fresh engine ranks differently");
    assert_eq!(unsafe { rgdb_engine_restore(fresh, path.as_ptr()) }, 0, "{}", last_error());
    // a restore rebuilds the similarity matrix from the saved counts at once; the trained engine only does
    // that every rebuild_every_n events, so bring it to the same point before comparing
    assert_eq!(unsafe { rgdb_engine_restore(trained, path.as_ptr()) }, 0, "{}", last_error());
    assert_eq!(run(fresh).0, run(trained).0, "restored engine must rank as the trained one");
    let cold = new_engine(4, &es, &NAMES);
    assert_ne!(run(fresh).0, run(cold).0, "the restore must carry the learning");

    // a different relation vocabulary is refused, and NULL / missing paths are errors, not crashes
    let other = new_engine(4, &es, &["w", "x", "y", "z"]);
    assert_ne!(unsafe { rgdb_engine_restore(other, path.as_ptr()) }, 0);
    assert!(last_error().contains("restore"), "{}", last_error());
    assert_ne!(unsafe { rgdb_engine_restore(fresh, std::ptr::null()) }, 0);
    let missing = CString::new(dir.join("nope").to_str().unwrap()).unwrap();
    assert_ne!(unsafe { rgdb_engine_restore(fresh, missing.as_ptr()) }, 0);
    for h in [trained, fresh, other, cold] {
        unsafe { rgdb_engine_free(h) };
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn profile_classes_learn_apart() {
    let es = edges();
    let h = new_engine(4, &es, &NAMES);
    let seeds = [RgdbScored { node: 0, score: 1.0 }];
    let p = RgdbQueryParams { max_depth: 4, min_intensity: 0.0, depth_weights: std::ptr::null(), n_depth_weights: 0 };
    let run = |class: Option<u32>| {
        let (mut out, mut len, mut qid) = (std::ptr::null_mut(), 0usize, 0u64);
        let rc = match class {
            Some(c) => unsafe { rgdb_engine_query_hinted_class(h, seeds.as_ptr(), 1, &p, 2, c, &mut out, &mut len, &mut qid) },
            None => unsafe { rgdb_engine_query_hinted(h, seeds.as_ptr(), 1, &p, 2, &mut out, &mut len, &mut qid) },
        };
        assert_eq!(rc, 0, "{}", last_error());
        let v = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
        unsafe { rgdb_scored_free(out, len) };
        (v, qid)
    };
    let score = |v: &[RgdbScored], n: u32| v.iter().find(|s| s.node == n).map_or(0.0, |s| s.score);
    // hop-2 questions of class 7 are answered at node 1 (depth 1), those of class 8 at node 2 (depth 2)
    for _ in 0..50 {
        let (_, q7) = run(Some(7));
        assert_eq!(unsafe { rgdb_engine_feedback(h, q7, 1, 1.0) }, 0, "{}", last_error());
        let (_, q8) = run(Some(8));
        assert_eq!(unsafe { rgdb_engine_feedback(h, q8, 2, 1.0) }, 0, "{}", last_error());
    }
    let ratio = |v: &[RgdbScored]| score(v, 1) / score(v, 2).max(1e-9);
    let (c7, _) = run(Some(7));
    let (c8, _) = run(Some(8));
    let (shared, _) = run(None);
    assert!(ratio(&c7) > ratio(&shared) && ratio(&shared) > ratio(&c8), "c7 {c7:?}
shared {shared:?}
c8 {c8:?}");
    // a class with no feedback ranks like the shared weighting
    let (c9, _) = run(Some(9));
    assert_eq!(ratio(&c9), ratio(&shared));
    unsafe { rgdb_engine_free(h) };
}

#[test]
fn explain_and_aggregate_match_rust_api() {
    let es = edges();
    let h = new_engine(4, &es, &NAMES);
    assert!(!h.is_null(), "{}", last_error());
    let seeds = [RgdbScored { node: 0, score: 1.0 }];
    let p = RgdbQueryParams { max_depth: 3, min_intensity: 1e-6, depth_weights: std::ptr::null(), n_depth_weights: 0 };

    let targets = [2u32, 0, 9];
    let (mut paths, mut n_paths, mut hops, mut n_hops) = (std::ptr::null_mut(), 0usize, std::ptr::null_mut(), 0usize);
    let rc = unsafe {
        rgdb_engine_explain(h, seeds.as_ptr(), 1, &p, targets.as_ptr(), 3, &mut paths, &mut n_paths, &mut hops, &mut n_hops)
    };
    assert_eq!(rc, 0, "{}", last_error());
    let (ps, hs) = unsafe { (std::slice::from_raw_parts(paths, n_paths), std::slice::from_raw_parts(hops, n_hops)) };
    // 0 -a-> 1 -a-> 2; a seed explains itself with no hops; node 9 does not exist
    assert_eq!((ps.len(), ps[0].target, ps[0].seed, ps[0].first_hop, ps[0].n_hops), (2, 2, 0, 0, 2));
    assert_eq!(hs, [RgdbHop { node: 1, relation: 0 }, RgdbHop { node: 2, relation: 0 }]);
    assert_eq!((ps[1].target, ps[1].n_hops, ps[1].mass), (0, 0, 1.0));
    unsafe { rgdb_paths_free(paths, n_paths, hops, n_hops) };

    // members 0 and 2: node 1 links both (a^-1 to 0, a to 2); node 3 links only 0
    let run = |via: &[u16], weights: &[f32]| {
        let members = [0u32, 2];
        let (mut out, mut len) = (std::ptr::null_mut(), 0usize);
        let rc = unsafe {
            rgdb_engine_aggregate(h, members.as_ptr(), 2, via.as_ptr(), via.len(), weights.as_ptr(), weights.len(), 0, &mut out, &mut len)
        };
        if rc != 0 {
            return Err(last_error());
        }
        let v = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
        unsafe { rgdb_pairs_free(out, len) };
        Ok(v)
    };
    assert_eq!(run(&[], &[]).unwrap(), vec![RgdbPair { a: 0, b: 2, weight: 1.0, count: 1 }]);
    assert_eq!(run(&[0], &[]).unwrap(), vec![]); // over `a` alone node 1 reaches only node 2
    assert_eq!(run(&[], &[1.0, 2.5, 1.0, 1.0]).unwrap()[0].weight, 2.5);
    assert!(run(&[], &[1.0]).unwrap_err().contains("node_weights"));
    unsafe { rgdb_engine_free(h) };
}
