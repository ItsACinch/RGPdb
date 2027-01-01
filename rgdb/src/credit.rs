//! Backward credit pass: attribute a rewarded answer to relation transitions.

use hashbrown::{HashMap, HashSet};

use crate::graph::{Graph, NodeId, RelationId};
use crate::propagation::{PropagationParams, MAX_PASSTHROUGH};
use crate::relation::RelationVocab;

/// A propagation state: a node, plus the relation of the edge we arrived by.
/// `None` only on the seed of an untyped query.
type State = (NodeId, Option<RelationId>);

/// Σ over `u`'s out-edges of `(1 - attenuation)`, memoized.
fn out_weight_sum(graph: &Graph, u: NodeId, cache: &mut HashMap<NodeId, f32>) -> f32 {
    if let Some(&d) = cache.get(&u) {
        return d;
    }
    let mut s = 0.0f32;
    for (_v, ep) in graph.neighbors(u) {
        s += (1.0 - ep.attenuation).max(0.0);
    }
    cache.insert(u, s);
    s
}

/// Weight of the hop `(u, r_in) --[r_out]--> v`, identical to the forward kernel's.
fn hop_weight(
    graph: &Graph,
    vocab: &RelationVocab,
    u: NodeId,
    r_in: Option<RelationId>,
    r_out: RelationId,
    base: f32,
    denom: f32,
) -> f32 {
    if base <= 0.0 || denom <= 0.0 {
        return 0.0;
    }
    let props = graph.node_props()[u as usize];
    if props.reflection <= 0.0 {
        return 0.0;
    }
    let p = base / denom;
    let sim = match r_in {
        Some(a) => vocab.similarity(a, r_out),
        None => 1.0,
    };
    let sim_term = if props.refraction_index == 1.0 { sim } else { sim.powf(props.refraction_index) };
    props.reflection * p * sim_term
}

/// An arrival inside a hop: (node, relation arrived on). Kept per number of passthroughs already made
/// in that hop (`Graph::transparency`; index 0 = straight off the hop's edge).
type Arrival = (NodeId, RelationId);
type Arrivals = Vec<HashMap<Arrival, f32>>;

/// Share of an arrival that node `v` hands on when it arrives after `pass` passthroughs.
fn pass_share(graph: &Graph, v: NodeId, pass: usize) -> f32 {
    if pass < MAX_PASSTHROUGH { graph.transparency(v) } else { 0.0 }
}

/// Weight of the passthrough `(v, r_in) --[r_out]--> x` per unit handed on: the edge share and
/// refraction of a hop, without the reflection (the kernel's `pass_through`).
fn pass_weight(graph: &Graph, vocab: &RelationVocab, v: NodeId, r_in: RelationId, r_out: RelationId, base: f32, denom: f32) -> f32 {
    if base <= 0.0 || denom <= 0.0 {
        return 0.0;
    }
    let rix = graph.node_props()[v as usize].refraction_index;
    let sim = vocab.similarity(r_in, r_out);
    (base / denom) * if rix == 1.0 { sim } else { sim.powf(rix) }
}

/// Value of an arrival per pass count, given the value `kept` of what a node keeps: a node with
/// transparency `t` keeps `1 - t` and hands `t` on to its neighbours, which arrive one pass later.
fn arrival_values(
    graph: &Graph,
    vocab: &RelationVocab,
    ball: &[Vec<Arrival>],
    kept: &HashMap<State, f32>,
    denom_cache: &mut HashMap<NodeId, f32>,
) -> Arrivals {
    let mut out: Arrivals = vec![HashMap::new(); MAX_PASSTHROUGH + 1];
    for pass in (0..=MAX_PASSTHROUGH).rev() {
        let mut cur: HashMap<Arrival, f32> = HashMap::with_capacity(ball[pass].len());
        for &(v, r) in &ball[pass] {
            let t = pass_share(graph, v, pass);
            let mut acc = (1.0 - t) * kept.get(&(v, Some(r))).copied().unwrap_or(0.0);
            if t > 0.0 {
                let denom = out_weight_sum(graph, v, denom_cache);
                for (x, ep) in graph.neighbors(v) {
                    let base = (1.0 - ep.attenuation).max(0.0);
                    if let Some(&bx) = out[pass + 1].get(&(x, ep.relation)) {
                        acc += t * pass_weight(graph, vocab, v, r, ep.relation, base, denom) * bx;
                    }
                }
            }
            cur.insert((v, r), acc);
        }
        out[pass] = cur;
    }
    out
}

/// True when this query passes light through transparent nodes.
fn transparent(graph: &Graph, params: &PropagationParams) -> bool {
    graph.has_transparency() && !params.opaque
}

/// `F[k]` = mass at each state after exactly `k` hops. Mirrors the forward kernel. With transparent
/// nodes, also the arrivals inside each hop (`[k][pass]`; empty otherwise).
fn forward(
    graph: &Graph,
    vocab: &RelationVocab,
    seeds: &[(NodeId, f32)],
    query_relation: Option<RelationId>,
    params: &PropagationParams,
    denom_cache: &mut HashMap<NodeId, f32>,
) -> (Vec<HashMap<State, f32>>, Vec<Arrivals>) {
    let d = params.max_depth;
    let n = graph.num_nodes();
    let mut f: Vec<HashMap<State, f32>> = vec![HashMap::new(); d + 1];
    let through = transparent(graph, params);
    let mut arr: Vec<Arrivals> = vec![vec![HashMap::new(); if through { MAX_PASSTHROUGH + 1 } else { 0 }]; d + 1];

    for &(s, m) in seeds {
        if (s as usize) < n && m >= params.min_intensity && m > 0.0 {
            *f[0].entry((s, query_relation)).or_insert(0.0) += m;
        }
    }

    for k in 0..d {
        let current: Vec<(State, f32)> = f[k].iter().map(|(&s, &m)| (s, m)).collect();
        for ((u, r_in), mass) in current {
            if mass <= 0.0 || mass < params.min_intensity {
                continue;
            }
            let denom = out_weight_sum(graph, u, denom_cache);
            if denom <= 0.0 {
                continue;
            }
            for (v, ep) in graph.neighbors(u) {
                let base = (1.0 - ep.attenuation).max(0.0);
                let w = hop_weight(graph, vocab, u, r_in, ep.relation, base, denom);
                let t = mass * w;
                if t <= 0.0 || t < params.min_intensity {
                    continue;
                }
                if through {
                    *arr[k + 1][0].entry((v, ep.relation)).or_insert(0.0) += t;
                } else {
                    *f[k + 1].entry((v, Some(ep.relation))).or_insert(0.0) += t;
                }
            }
        }
        for pass in 0..arr[k + 1].len() {
            let here: Vec<(Arrival, f32)> = arr[k + 1][pass].iter().map(|(&a, &m)| (a, m)).collect();
            for ((v, r), mass) in here {
                let t = pass_share(graph, v, pass);
                if t < 1.0 {
                    *f[k + 1].entry((v, Some(r))).or_insert(0.0) += mass * (1.0 - t);
                }
                let on = mass * t;
                if on <= 0.0 || on < params.min_intensity {
                    continue;
                }
                let denom = out_weight_sum(graph, v, denom_cache);
                for (x, ep) in graph.neighbors(v) {
                    let base = (1.0 - ep.attenuation).max(0.0);
                    let amount = on * pass_weight(graph, vocab, v, r, ep.relation, base, denom);
                    if amount <= 0.0 || amount < params.min_intensity {
                        continue;
                    }
                    *arr[k + 1][pass + 1].entry((x, ep.relation)).or_insert(0.0) += amount;
                }
            }
        }
    }
    (f, arr)
}

/// `B[j][(v,r)]` = total weight of continuations from `(v,r)` that arrive at `target`
/// within `j` more hops. Backward in *depth budget*, forward in *graph direction* —
/// so this needs only out-adjacency, never a reverse index.
fn backward(
    graph: &Graph,
    vocab: &RelationVocab,
    target: NodeId,
    ball: &[State],
    arrivals: &[Vec<Arrival>],
    params: &PropagationParams,
    denom_cache: &mut HashMap<NodeId, f32>,
) -> Vec<HashMap<State, f32>> {
    let d = params.max_depth;
    let mut b: Vec<HashMap<State, f32>> = vec![HashMap::new(); d + 1];

    for &st in ball {
        b[0].insert(st, if st.0 == target { 1.0 } else { 0.0 });
    }

    for j in 1..=d {
        // with transparent nodes, a hop lands on an arrival, which is worth what is kept along its passes
        let landed = (!arrivals.is_empty()).then(|| arrival_values(graph, vocab, arrivals, &b[j - 1], denom_cache));
        let mut cur: HashMap<State, f32> = HashMap::with_capacity(ball.len());
        for &(v, r) in ball {
            // Exact remaining length: no target re-add. B[j] is mass over
            // continuations of EXACTLY j more hops. (b[0] still seeds [v==target].)
            let mut acc = 0.0f32;
            let denom = out_weight_sum(graph, v, denom_cache);
            if denom > 0.0 {
                for (x, ep) in graph.neighbors(v) {
                    let base = (1.0 - ep.attenuation).max(0.0);
                    let w = hop_weight(graph, vocab, v, r, ep.relation, base, denom);
                    if w <= 0.0 {
                        continue;
                    }
                    let bx = match &landed {
                        Some(a) => a[0].get(&(x, ep.relation)),
                        None => b[j - 1].get(&(x, Some(ep.relation))),
                    };
                    if let Some(&bx) = bx {
                        acc += w * bx;
                    }
                }
            }
            cur.insert((v, r), acc);
        }
        b[j] = cur;
    }
    b
}

fn ball_of(f: &[HashMap<State, f32>]) -> Vec<State> {
    let mut set: HashSet<State> = HashSet::new();
    for m in f {
        for k in m.keys() {
            set.insert(*k);
        }
    }
    set.into_iter().collect()
}

/// Every arrival seen at each pass count, over all hops (empty when no node is transparent).
fn arrival_ball(arr: &[Arrivals]) -> Vec<Vec<Arrival>> {
    let passes = arr.first().map_or(0, Vec::len);
    (0..passes)
        .map(|p| arr.iter().flat_map(|a| a[p].keys().copied()).collect::<HashSet<Arrival>>().into_iter().collect())
        .collect()
}

/// L1-normalized credit per `(r_in, r_out)` transition for a rewarded `target`.
/// Empty when the target is unreachable within `max_depth`.
///
/// NOTE: `params.schedule` is ignored here (transition credit is a global-matrix
/// concern). The forward/backward invariant holds only when `schedule == None`.
///
/// # Pruning bias (production)
///
/// The forward pass prunes states below `params.min_intensity`; the backward DP
/// does not. With pruning on (the production default), transitions that the
/// current matrix penalizes carry less mass, decay toward the threshold sooner,
/// and are therefore more likely to be dropped from the ball entirely — so they
/// receive systematically *less* credit than their true unpruned share. Credit is
/// flow-proportional by design, so some of this is intended; the pruning amplifies
/// it, and it can be self-reinforcing (a penalized transition earns less evidence,
/// so it stays penalized).
///
/// The do-no-harm uniform cold start mitigates this: when learning begins every
/// similarity is 1.0, so there is no differential pruning at the point the first
/// evidence is gathered. Set `min_intensity = 0.0` for an exact, unbiased credit.
pub fn credit(
    graph: &Graph,
    vocab: &RelationVocab,
    seeds: &[(NodeId, f32)],
    query_relation: Option<RelationId>,
    target: NodeId,
    params: &PropagationParams,
) -> Vec<(RelationId, RelationId, f32)> {
    let d = params.max_depth;
    if (target as usize) >= graph.num_nodes() || d == 0 {
        return Vec::new();
    }

    let mut denom_cache: HashMap<NodeId, f32> = HashMap::new();
    let (f, arr) = forward(graph, vocab, seeds, query_relation, params, &mut denom_cache);
    let ball = ball_of(&f);
    let arrivals = arrival_ball(&arr);
    let b = backward(graph, vocab, target, &ball, &arrivals, params, &mut denom_cache);

    // c[L] weights a path of total length L. A hop at forward position k+1 with j
    // hops remaining sits on a length-(k+1+j) path. Precompute per forward level k:
    //   G_k[(v,r)] = Σ_{j=0}^{d-k-1} c[k+1+j] · B[j][(v,r)]
    // so the flow loop stays O(edges) rather than O(edges · d).
    let c = params.depth_weights.as_ref().map(|w| w.as_slice());
    debug_assert!(
        c.map_or(true, |cc| cc.len() == params.max_depth + 1),
        "depth_weights length must equal max_depth + 1"
    );
    let weight_at = |depth: usize| -> f32 { c.map_or(1.0, |cc| cc[depth]) };
    let mut gk: Vec<HashMap<State, f32>> = vec![HashMap::new(); d];
    for k in 0..d {
        let budget = d - k - 1;
        let mut acc: HashMap<State, f32> = HashMap::new();
        for j in 0..=budget {
            let wj = weight_at(k + 1 + j);
            if wj == 0.0 {
                continue;
            }
            for (&st, &val) in &b[j] {
                *acc.entry(st).or_insert(0.0) += wj * val;
            }
        }
        gk[k] = acc;
    }

    let mut flow: HashMap<(RelationId, RelationId), f32> = HashMap::new();
    for k in 0..d {
        let landed = (!arrivals.is_empty()).then(|| arrival_values(graph, vocab, &arrivals, &gk[k], &mut denom_cache));
        let states: Vec<(State, f32)> = f[k].iter().map(|(&s, &m)| (s, m)).collect();
        for ((u, r_in), mass) in states {
            if mass <= 0.0 {
                continue;
            }
            // An untyped first hop has no source relation, so it credits nothing.
            let r_from = match r_in {
                Some(a) => a,
                None => continue,
            };
            let denom = out_weight_sum(graph, u, &mut denom_cache);
            if denom <= 0.0 {
                continue;
            }
            for (v, ep) in graph.neighbors(u) {
                let base = (1.0 - ep.attenuation).max(0.0);
                let w = hop_weight(graph, vocab, u, r_in, ep.relation, base, denom);
                if w <= 0.0 {
                    continue;
                }
                let bv = match &landed {
                    Some(a) => a[0].get(&(v, ep.relation)),
                    None => gk[k].get(&(v, Some(ep.relation))),
                };
                let bv = bv.copied().unwrap_or(0.0);
                if bv <= 0.0 {
                    continue;
                }
                *flow.entry((r_from, ep.relation)).or_insert(0.0) += mass * w * bv;
            }
        }
        // the transition made inside a transparent node is credited like any other
        let Some(landed) = landed else { continue };
        for pass in 0..MAX_PASSTHROUGH {
            for (&(v, r), &mass) in &arr[k + 1][pass] {
                let on = mass * pass_share(graph, v, pass);
                if on <= 0.0 {
                    continue;
                }
                let denom = out_weight_sum(graph, v, &mut denom_cache);
                for (x, ep) in graph.neighbors(v) {
                    let base = (1.0 - ep.attenuation).max(0.0);
                    let bx = landed[pass + 1].get(&(x, ep.relation)).copied().unwrap_or(0.0);
                    if bx > 0.0 {
                        *flow.entry((r, ep.relation)).or_insert(0.0) += on * pass_weight(graph, vocab, v, r, ep.relation, base, denom) * bx;
                    }
                }
            }
        }
    }

    let total: f32 = flow.values().sum();
    if total <= 0.0 {
        return Vec::new();
    }
    flow.into_iter().map(|((a, bb), v)| (a, bb, v / total)).collect()
}

/// Diagnostic: `Σ_seeds seed_mass · Σ_L depth_weights[L] · B_exact[L][(seed, query_relation)]`.
/// Equals `propagate(..., params)[target]` exactly when `params.min_intensity == 0.0`.
/// At `depth_weights = None` (uniform) this reduces to the at-most-`max_depth` mass.
///
/// NOTE: `params.schedule` is ignored here (transition credit is a global-matrix
/// concern). The forward/backward invariant holds only when `schedule == None`.
pub fn backward_mass_at_target(
    graph: &Graph,
    vocab: &RelationVocab,
    seeds: &[(NodeId, f32)],
    query_relation: Option<RelationId>,
    target: NodeId,
    params: &PropagationParams,
) -> f32 {
    let d = params.max_depth;
    if (target as usize) >= graph.num_nodes() {
        return 0.0;
    }
    let mut denom_cache: HashMap<NodeId, f32> = HashMap::new();
    let (f, arr) = forward(graph, vocab, seeds, query_relation, params, &mut denom_cache);
    let ball = ball_of(&f);
    let arrivals = arrival_ball(&arr);
    let b = backward(graph, vocab, target, &ball, &arrivals, params, &mut denom_cache);

    let c = params.depth_weights.as_ref().map(|w| w.as_slice());
    debug_assert!(
        c.map_or(true, |cc| cc.len() == params.max_depth + 1),
        "depth_weights length must equal max_depth + 1"
    );
    let weight_at = |depth: usize| -> f32 { c.map_or(1.0, |cc| cc[depth]) };
    seeds
        .iter()
        .map(|&(s, m)| {
            let per_seed: f32 = (0..=d)
                .map(|l| weight_at(l) * b[l].get(&(s, query_relation)).copied().unwrap_or(0.0))
                .sum();
            m * per_seed
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{EdgeProps, Graph, NodeProps};
    use crate::propagation::{propagate, PropagationParams};
    use crate::relation::RelationVocab;

    fn exact() -> PropagationParams {
        // The forward/backward invariant is exact only without pruning.
        PropagationParams { max_depth: 4, min_intensity: 0.0, depth_weights: None, schedule: None, opaque: false }
    }

    fn chain() -> Graph {
        let e = |dst| (dst, EdgeProps { attenuation: 0.0, relation: 0, is_portal: false });
        let adj = vec![vec![e(1)], vec![e(2)], vec![e(3)], vec![]];
        Graph::from_adjacency(4, adj, NodeProps::default()).unwrap()
    }

    /// 0 -(A)-> 1 -(B)-> 2, with sim(A,B) = 0.5
    fn two_relation() -> (Graph, RelationVocab) {
        let ea = (1u32, EdgeProps { attenuation: 0.0, relation: 0, is_portal: false });
        let eb = (2u32, EdgeProps { attenuation: 0.0, relation: 1, is_portal: false });
        let g = Graph::from_adjacency(3, vec![vec![ea], vec![eb], vec![]], NodeProps::default()).unwrap();
        let v = RelationVocab::new(vec!["A".into(), "B".into()], vec![1.0, 0.5, 0.5, 1.0]).unwrap();
        (g, v)
    }

    /// 0 -A-> 1 -B-> 2 -A-> 3 with node 1 transparent: the kernel reaches 2 in one hop and 3 in two.
    fn through() -> (Graph, RelationVocab) {
        let e = |dst, relation| (dst, EdgeProps { attenuation: 0.0, relation, is_portal: false });
        let adj = vec![vec![e(1, 0)], vec![e(2, 1)], vec![e(3, 0)], vec![]];
        let mut g = Graph::from_adjacency(4, adj, NodeProps::default()).unwrap();
        g.set_transparency(vec![0.0, 1.0, 0.0, 0.0]).unwrap();
        (g, RelationVocab::new(vec!["A".into(), "B".into()], vec![1.0, 0.5, 0.5, 1.0]).unwrap())
    }

    #[test]
    fn backward_matches_forward_through_transparent_nodes() {
        let (mut g, v) = through();
        for t in [1.0, 0.4] {
            g.set_transparency(vec![0.0, t, t, 0.0]).unwrap(); // node 2 too: a chain of two
            for depth in [1, 2, 4] {
                let p = PropagationParams { max_depth: depth, ..exact() };
                let fwd = propagate(&g, &v, &[(0, 1.0)], Some(0), &p);
                for target in 1..4u32 {
                    let want = fwd.get(&target).copied().unwrap_or(0.0);
                    let bwd = backward_mass_at_target(&g, &v, &[(0, 1.0)], Some(0), target, &p);
                    assert!((bwd - want).abs() < 1e-5, "t {t} depth {depth} target {target}: bwd {bwd} != fwd {want}");
                }
            }
        }
    }

    #[test]
    fn credit_flows_through_a_transparent_node() {
        let (g, v) = through();
        // one hop: 0 -A-> (1) -B-> 2. Unreachable in one hop if node 1 were opaque.
        let p = PropagationParams { max_depth: 1, ..exact() };
        let mut c = credit(&g, &v, &[(0, 1.0)], Some(0), 2, &p);
        c.sort_by_key(|&(a, b, _)| (a, b));
        assert_eq!(c.iter().map(|&(a, b, _)| (a, b)).collect::<Vec<_>>(), vec![(0, 0), (0, 1)]);
        assert!((c[0].2 - 0.5).abs() < 1e-5 && (c[1].2 - 0.5).abs() < 1e-5, "{c:?}");
        // the opaque query credits as before the graph had transparent nodes
        let opaque = PropagationParams { opaque: true, ..p.clone() };
        assert!(credit(&g, &v, &[(0, 1.0)], Some(0), 2, &opaque).is_empty());
        let deep = PropagationParams { opaque: true, ..exact() };
        let mut plain = through().0;
        plain.set_transparency(vec![0.0; 4]).unwrap();
        assert_eq!(credit(&g, &v, &[(0, 1.0)], Some(0), 3, &deep), credit(&plain, &v, &[(0, 1.0)], Some(0), 3, &exact()));
    }

    #[test]
    fn credits_are_l1_normalized() {
        let g = chain();
        let v = RelationVocab::uniform(1);
        let c = credit(&g, &v, &[(0, 1.0)], Some(0), 3, &exact());
        let total: f32 = c.iter().map(|&(_, _, x)| x).sum();
        assert!((total - 1.0).abs() < 1e-5, "got {total}");
    }

    #[test]
    fn chain_credits_only_the_diagonal() {
        let g = chain();
        let v = RelationVocab::uniform(1);
        let c = credit(&g, &v, &[(0, 1.0)], Some(0), 3, &exact());
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].0, c[0].1), (0, 0));
        assert!((c[0].2 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn two_relation_splits_credit_evenly() {
        let (g, v) = two_relation();
        let mut c = credit(&g, &v, &[(0, 1.0)], Some(0), 2, &exact());
        c.sort_by_key(|&(a, b, _)| (a, b));
        assert_eq!(c.len(), 2);
        assert_eq!((c[0].0, c[0].1), (0, 0));
        assert!((c[0].2 - 0.5).abs() < 1e-5, "diag got {}", c[0].2);
        assert_eq!((c[1].0, c[1].1), (0, 1));
        assert!((c[1].2 - 0.5).abs() < 1e-5, "off-diag got {}", c[1].2);
    }

    #[test]
    fn unreachable_target_yields_no_credit() {
        // node 3 has no path from node 2 in this 4-node graph with only 0->1
        let e = (1u32, EdgeProps { attenuation: 0.0, relation: 0, is_portal: false });
        let g = Graph::from_adjacency(4, vec![vec![e], vec![], vec![], vec![]], NodeProps::default()).unwrap();
        let v = RelationVocab::uniform(1);
        assert!(credit(&g, &v, &[(0, 1.0)], Some(0), 3, &exact()).is_empty());
    }

    #[test]
    fn untyped_query_skips_the_first_hop_transition() {
        // query_relation = None => the single hop has r_in = None => no transition
        let e = (1u32, EdgeProps { attenuation: 0.0, relation: 0, is_portal: false });
        let g = Graph::from_adjacency(2, vec![vec![e], vec![]], NodeProps::default()).unwrap();
        let v = RelationVocab::uniform(1);
        assert!(credit(&g, &v, &[(0, 1.0)], None, 1, &exact()).is_empty());
    }

    // THE cross-check: backward value at the seed == forward mass at the target.
    #[test]
    fn backward_matches_forward_on_chain() {
        let g = chain();
        let v = RelationVocab::uniform(1);
        let p = exact();
        let fwd = *propagate(&g, &v, &[(0, 1.0)], Some(0), &p).get(&3).unwrap();
        let bwd = backward_mass_at_target(&g, &v, &[(0, 1.0)], Some(0), 3, &p);
        assert!((fwd - 0.614125).abs() < 1e-5, "kernel value drifted: {fwd}");
        assert!((bwd - fwd).abs() < 1e-5, "bwd {bwd} != fwd {fwd}");
    }

    #[test]
    fn backward_matches_forward_with_refraction() {
        let (g, v) = two_relation();
        let p = exact();
        let fwd = *propagate(&g, &v, &[(0, 1.0)], Some(0), &p).get(&2).unwrap();
        let bwd = backward_mass_at_target(&g, &v, &[(0, 1.0)], Some(0), 2, &p);
        assert!((fwd - 0.36125).abs() < 1e-5, "kernel value drifted: {fwd}");
        assert!((bwd - fwd).abs() < 1e-5, "bwd {bwd} != fwd {fwd}");
    }

    #[test]
    fn backward_matches_forward_on_multipath() {
        // 0 -> 1 -> 2 and 0 -> 2 (two paths to node 2)
        let e = |dst| (dst, EdgeProps { attenuation: 0.0, relation: 0, is_portal: false });
        let g = Graph::from_adjacency(3, vec![vec![e(1), e(2)], vec![e(2)], vec![]], NodeProps::default()).unwrap();
        let v = RelationVocab::uniform(1);
        let p = exact();
        let fwd = *propagate(&g, &v, &[(0, 1.0)], Some(0), &p).get(&2).unwrap();
        let bwd = backward_mass_at_target(&g, &v, &[(0, 1.0)], Some(0), 2, &p);
        assert!((fwd - 0.78625).abs() < 1e-5, "kernel value drifted: {fwd}");
        assert!((bwd - fwd).abs() < 1e-5, "bwd {bwd} != fwd {fwd}");
    }

    #[test]
    fn backward_matches_forward_when_target_has_out_edges() {
        // 0 -> 1 and 1 -> 1 (self-loop). The target is NOT a sink, so the
        // "+[v == target] at every budget j" branch runs with a real traversal out
        // of the target. The forward kernel counts EVERY arrival: 0.85 + 0.7225.
        let e = |dst| (dst, EdgeProps { attenuation: 0.0, relation: 0, is_portal: false });
        let g = Graph::from_adjacency(2, vec![vec![e(1)], vec![e(1)]], NodeProps::default()).unwrap();
        let v = RelationVocab::uniform(1);
        let p = PropagationParams { max_depth: 2, min_intensity: 0.0, depth_weights: None, schedule: None, opaque: false };
        let fwd = *propagate(&g, &v, &[(0, 1.0)], Some(0), &p).get(&1).unwrap();
        let bwd = backward_mass_at_target(&g, &v, &[(0, 1.0)], Some(0), 1, &p);
        assert!((fwd - 1.5725).abs() < 1e-5, "forward drifted: {fwd}");
        assert!((bwd - fwd).abs() < 1e-5, "bwd {bwd} != fwd {fwd}");
    }

    #[test]
    fn untyped_seed_still_credits_later_typed_hops() {
        // query_relation = None: hop 1 has r_in = None and credits nothing, but its
        // mass must still reach hop 2, whose (A -> B) transition takes ALL the credit.
        let ea = (1u32, EdgeProps { attenuation: 0.0, relation: 0, is_portal: false });
        let eb = (2u32, EdgeProps { attenuation: 0.0, relation: 1, is_portal: false });
        let g = Graph::from_adjacency(3, vec![vec![ea], vec![eb], vec![]], NodeProps::default()).unwrap();
        let v = RelationVocab::uniform(2);
        let p = PropagationParams { max_depth: 2, min_intensity: 0.0, depth_weights: None, schedule: None, opaque: false };
        let c = credit(&g, &v, &[(0, 1.0)], None, 2, &p);
        assert_eq!(c.len(), 1, "only the typed second hop is credited");
        assert_eq!((c[0].0, c[0].1), (0, 1));
        assert!((c[0].2 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn backward_matches_forward_with_attenuation() {
        // node 0 has two out-edges with different attenuation => p(0->1) = 1.0/1.5
        let e1 = (1u32, EdgeProps { attenuation: 0.0, relation: 0, is_portal: false });
        let e2 = (2u32, EdgeProps { attenuation: 0.5, relation: 0, is_portal: false });
        let g = Graph::from_adjacency(3, vec![vec![e1, e2], vec![], vec![]], NodeProps::default()).unwrap();
        let v = RelationVocab::uniform(1);
        let p = PropagationParams { max_depth: 1, min_intensity: 0.0, depth_weights: None, schedule: None, opaque: false };
        let fwd = *propagate(&g, &v, &[(0, 1.0)], Some(0), &p).get(&1).unwrap();
        let bwd = backward_mass_at_target(&g, &v, &[(0, 1.0)], Some(0), 1, &p);
        let expected = 0.85f32 * (1.0 / 1.5); // reflection * p(0->1)
        assert!((fwd - expected).abs() < 1e-5, "forward {fwd} != {expected}");
        assert!((bwd - fwd).abs() < 1e-5, "bwd {bwd} != fwd {fwd}");
    }

    #[test]
    fn backward_matches_forward_with_multiple_seeds() {
        let g = chain();
        let v = RelationVocab::uniform(1);
        let p = exact();
        let seeds = [(0u32, 0.5f32), (1u32, 0.5f32)];
        let fwd = *propagate(&g, &v, &seeds, Some(0), &p).get(&3).unwrap();
        let bwd = backward_mass_at_target(&g, &v, &seeds, Some(0), 3, &p);
        assert!((bwd - fwd).abs() < 1e-5, "bwd {bwd} != fwd {fwd}");
    }

    /// 0 -A-> 3 (length 1) and 0 -A-> 1 -B-> 3 (length 2). Target 3 is reachable at
    /// two DIFFERENT path lengths, so depth weights change both the forward readout
    /// and the credit attribution — the discriminating fixture.
    fn two_lengths() -> (Graph, RelationVocab) {
        let a3 = (3u32, EdgeProps { attenuation: 0.0, relation: 0, is_portal: false });
        let a1 = (1u32, EdgeProps { attenuation: 0.0, relation: 0, is_portal: false });
        let b3 = (3u32, EdgeProps { attenuation: 0.0, relation: 1, is_portal: false });
        let g = Graph::from_adjacency(
            4,
            vec![vec![a3, a1], vec![b3], vec![], vec![]],
            NodeProps::default(),
        )
        .unwrap();
        let v = RelationVocab::new(vec!["A".into(), "B".into()], vec![1.0, 0.5, 0.5, 1.0]).unwrap();
        (g, v)
    }

    fn params_with(c: Option<crate::depth_weights::DepthWeights>) -> PropagationParams {
        PropagationParams { max_depth: 2, min_intensity: 0.0, depth_weights: c, schedule: None, opaque: false }
    }

    #[test]
    fn generalized_invariant_holds_under_depth_weights() {
        use crate::depth_weights::DepthWeights;
        let (g, v) = two_lengths();
        // (depth weights, expected forward mass at target 3)
        //   terminal(1): only the length-1 direct path  = 0.85 * 0.5 = 0.425
        //   terminal(2): only the length-2 path 0-A->1-B->3 = 0.425 * 0.425 = 0.180625
        //   [0,1,1]:     both                              = 0.605625
        let cases = [
            (DepthWeights::terminal(2, 1).unwrap(), 0.425_f32),
            (DepthWeights::terminal(2, 2).unwrap(), 0.180625_f32),
            (DepthWeights::from_vec(vec![0.0, 1.0, 1.0], 2).unwrap(), 0.605625_f32),
        ];
        for (c, expected_fwd) in cases {
            let p = params_with(Some(c));
            let fwd = *propagate(&g, &v, &[(0, 1.0)], Some(0), &p).get(&3).unwrap();
            let bwd = backward_mass_at_target(&g, &v, &[(0, 1.0)], Some(0), 3, &p);
            assert!((fwd - expected_fwd).abs() < 1e-5, "fwd {fwd} != expected {expected_fwd}");
            assert!((bwd - fwd).abs() < 1e-5, "bwd {bwd} != fwd {fwd}");
        }
    }

    #[test]
    fn terminal_credit_selects_paths_by_length() {
        use crate::depth_weights::DepthWeights;
        let (g, v) = two_lengths();
        // terminal(1): only the direct 0-A->3 hop earns credit -> (A, A) at 100%.
        let c1 = credit(&g, &v, &[(0, 1.0)], Some(0), 3, &params_with(Some(DepthWeights::terminal(2, 1).unwrap())));
        assert_eq!(c1.len(), 1);
        assert_eq!((c1[0].0, c1[0].1), (0, 0));
        assert!((c1[0].2 - 1.0).abs() < 1e-5);

        // terminal(2): only the 0-A->1-B->3 path -> credit split across (A,A) and (A,B).
        let mut c2 = credit(&g, &v, &[(0, 1.0)], Some(0), 3, &params_with(Some(DepthWeights::terminal(2, 2).unwrap())));
        c2.sort_by_key(|&(a, b, _)| (a, b));
        assert_eq!(c2.len(), 2);
        assert_eq!((c2[0].0, c2[0].1), (0, 0));
        assert_eq!((c2[1].0, c2[1].1), (0, 1));
        assert!((c2[0].2 - 0.5).abs() < 1e-5, "(A,A) got {}", c2[0].2);
        assert!((c2[1].2 - 0.5).abs() < 1e-5, "(A,B) got {}", c2[1].2);
    }
}
