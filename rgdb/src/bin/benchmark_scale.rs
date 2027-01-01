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
    let params = PropagationParams { max_depth, min_intensity: 1e-3, depth_weights: None, schedule: None, opaque: false };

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
