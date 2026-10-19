//! Native replay of an exported query workload (rgdb-eval/scripts/bench_rgdb_threads.py writes it):
//! the same graph, relation matrix, seeds and predicted schedules the Python and Neo4j runs used.
//! Each query: propagate from the topic entity with its schedule and terminal(len) depth readout,
//! then top-25 excluding the seed. Reports p50/p95 latency and queries/s per rayon pool size, and
//! MRR for workloads with answers (must match the Python run).
//!
//! cargo run --release --bin benchmark_workload -- <workload dir> [--reps N] [--threads 1,8,32] [--hold-ms N]
//! `--hold-ms` idles that long after the build and prints `PHASE ...` markers, so an outside monitor
//! (rgdb-eval/scripts/experiment_resources.py) can attribute memory and CPU to load / idle / each run.

use std::fs;
use std::time::Instant;

use rayon::prelude::*;
use rgdb::depth_weights::DepthWeights;
use rgdb::graph::{EdgeProps, Graph, NodeId, NodeProps, RelationId};
use rgdb::propagation::{propagate, PropagationParams};
use rgdb::relation::RelationVocab;

const MAX_DEPTH: usize = 4;
const MIN_INTENSITY: f32 = 1e-4;
const K: usize = 25;

struct Query { topic: NodeId, hop: usize, schedule: Vec<RelationId>, answers: Vec<NodeId> }

fn ids<T: std::str::FromStr>(s: &str) -> Vec<T> {
    if s == "-" { return vec![]; }
    s.split(',').filter_map(|x| x.parse().ok()).collect()
}

fn arg(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).expect("usage: benchmark_workload <dir> [--reps N] [--threads 1,8,32]");
    let reps: usize = arg(&args, "--reps").map(|s| s.parse().unwrap()).unwrap_or(10);
    let threads: Vec<usize> = arg(&args, "--threads").map(|s| ids(&s)).unwrap_or(vec![1, 2, 4, 8, 16, 32]);
    let hold_ms: u64 = arg(&args, "--hold-ms").map(|s| s.parse().unwrap()).unwrap_or(0);
    println!("PHASE start");

    let meta = fs::read_to_string(format!("{dir}/meta.txt")).unwrap();
    let m: Vec<usize> = meta.split_whitespace().map(|x| x.parse().unwrap()).collect();
    let (n, n_edges, n_rel) = (m[0], m[1], m[2]);
    let raw = fs::read(format!("{dir}/edges.bin")).unwrap();
    assert_eq!(raw.len(), n_edges * 12);
    let u = |i: usize| u32::from_le_bytes(raw[i..i + 4].try_into().unwrap());
    let t0 = Instant::now();
    let mut adj: Vec<Vec<(NodeId, EdgeProps)>> = vec![Vec::new(); n];
    for e in 0..n_edges {
        let (s, d, r) = (u(e * 12), u(e * 12 + 4), u(e * 12 + 8));
        adj[s as usize].push((d, EdgeProps { attenuation: 0.0, relation: r as RelationId, is_portal: false }));
    }
    let graph = Graph::from_adjacency(n, adj, NodeProps::default()).unwrap();
    let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let flat: Vec<f32> = fs::read_to_string(format!("{dir}/vocab.txt")).unwrap()
        .split_whitespace().map(|x| x.parse().unwrap()).collect();
    let vocab = RelationVocab::new((0..n_rel).map(|i| format!("r{i}")).collect(), flat).unwrap();
    let queries: Vec<Query> = fs::read_to_string(format!("{dir}/queries.txt")).unwrap().lines().map(|l| {
        let f: Vec<&str> = l.split_whitespace().collect();
        Query { topic: f[0].parse().unwrap(), hop: f[1].parse().unwrap(), schedule: ids(f[2]), answers: ids(f[3]) }
    }).collect();
    println!("PHASE loaded");
    std::thread::sleep(std::time::Duration::from_millis(hold_ms));
    println!("PHASE idle-end");
    println!("{dir}: {n} nodes, {n_edges} edges, {n_rel} relations, build {build_ms:.0} ms, {} queries x {reps}",
             queries.len());

    let run = |q: &Query| -> Vec<NodeId> {
        let mut w = vec![0.0f32; MAX_DEPTH + 1];
        let h = if q.schedule.is_empty() { q.hop } else { q.schedule.len() };
        w[h.clamp(1, MAX_DEPTH)] = 1.0;
        let params = PropagationParams {
            max_depth: MAX_DEPTH,
            min_intensity: MIN_INTENSITY,
            depth_weights: Some(DepthWeights::from_vec(w, MAX_DEPTH).unwrap()),
            schedule: if q.schedule.is_empty() { None } else { Some(q.schedule.clone()) },
        };
        let scores = propagate(&graph, &vocab, &[(q.topic, 1.0)], None, &params);
        let mut v: Vec<(NodeId, f32)> = scores.into_iter().filter(|(id, _)| *id != q.topic).collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        v.truncate(K);
        v.into_iter().map(|(id, _)| id).collect()
    };

    if queries.iter().any(|q| !q.answers.is_empty()) {
        let rr: f64 = queries.iter().map(|q| {
            let ranked = run(q);
            ranked.iter().position(|id| q.answers.contains(id)).map(|i| 1.0 / (i + 1) as f64).unwrap_or(0.0)
        }).sum();
        println!("MRR (all hops) {:.4}", rr / queries.len() as f64);
    }

    let work: Vec<&Query> = (0..reps).flat_map(|_| queries.iter()).collect();
    for &t in &threads {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap();
        println!("PHASE run-{t}-start");
        let start = Instant::now();
        let mut lat: Vec<f64> = pool.install(|| work.par_iter().map(|q| {
            let s = Instant::now();
            std::hint::black_box(run(q));
            s.elapsed().as_secs_f64() * 1e6
        }).collect());
        let wall = start.elapsed().as_secs_f64();
        println!("PHASE run-{t}-end {}", work.len());
        lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p = |x: f64| lat[((lat.len() - 1) as f64 * x) as usize];
        println!("threads {t:>2}: {:>9.0} q/s  p50 {:>7.1} us  p95 {:>7.1} us",
                 work.len() as f64 / wall, p(0.5), p(0.95));
    }
}
