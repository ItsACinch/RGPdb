//! Roll a graph up to weighted pairs of chosen nodes: the data behind an "explore" view.
//!
//! The caller names the `members` to draw (people, projects). Every other node is evidence: a node
//! whose out-edges reach two or more members ties each pair of them.

use crate::graph::{Graph, NodeId, RelationId};
use hashbrown::{HashMap, HashSet};

/// Two members and how strongly the graph ties them. `a < b`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairWeight {
    pub a: NodeId,
    pub b: NodeId,
    pub weight: f32,
    /// Evidence nodes behind the weight, plus one for a direct member-to-member edge.
    pub count: u32,
}

/// `via`: only these relations tie a node to a member (`None` = every relation).
/// `node_weights`: what each node counts for, one per node (`None` = 1.0). Zero removes a node
/// altogether, as member and as evidence; it is how a caller applies visibility, a date window or
/// any trust / recency weighting of its own.
/// An evidence node reaching `m` members adds `weight / (m - 1)` to each pair, so one that touches
/// many members ties each pair less. A direct edge between two members adds 1.0, once per pair.
/// Sorted by weight, heaviest first; `top` keeps that many (0 = all).
pub fn aggregate(
    graph: &Graph,
    members: &[NodeId],
    via: Option<&[RelationId]>,
    node_weights: Option<&[f32]>,
    top: usize,
) -> Vec<PairWeight> {
    let n = graph.num_nodes();
    let weight = |i: NodeId| node_weights.map_or(1.0, |w| w.get(i as usize).copied().unwrap_or(0.0));
    let member: HashSet<NodeId> = members.iter().copied().filter(|&m| (m as usize) < n && weight(m) > 0.0).collect();
    let mut pairs: HashMap<(NodeId, NodeId), (f32, u32)> = HashMap::new();
    let mut direct: HashSet<(NodeId, NodeId)> = HashSet::new();
    let mut linked: Vec<NodeId> = Vec::new();

    for i in 0..n as NodeId {
        let w = weight(i);
        if w <= 0.0 {
            continue;
        }
        linked.clear();
        for (v, ep) in graph.neighbors(i) {
            if v != i && member.contains(&v) && via.map_or(true, |rels| rels.contains(&ep.relation)) {
                linked.push(v);
            }
        }
        linked.sort_unstable();
        linked.dedup();
        if member.contains(&i) {
            for &v in &linked {
                if direct.insert((i.min(v), i.max(v))) {
                    let e = pairs.entry((i.min(v), i.max(v))).or_insert((0.0, 0));
                    e.0 += 1.0;
                    e.1 += 1;
                }
            }
        } else if linked.len() >= 2 {
            let share = w / (linked.len() - 1) as f32;
            for (k, &a) in linked.iter().enumerate() {
                for &b in &linked[k + 1..] {
                    let e = pairs.entry((a, b)).or_insert((0.0, 0));
                    e.0 += share;
                    e.1 += 1;
                }
            }
        }
    }

    let mut out: Vec<PairWeight> =
        pairs.into_iter().map(|((a, b), (weight, count))| PairWeight { a, b, weight, count }).collect();
    out.sort_by(|x, y| y.weight.total_cmp(&x.weight).then((x.a, x.b).cmp(&(y.a, y.b))));
    if top > 0 {
        out.truncate(top);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{EdgeProps, NodeProps};

    // members 0, 1, 2. Evidence 3 -> {0, 1}, 4 -> {0, 1, 2} over relation 0; 5 -> {1, 2} over relation 1;
    // and a direct member edge 0 -> 2, given in both directions.
    fn graph() -> Graph {
        let e = |dst: u32, relation: u16| (dst, EdgeProps { attenuation: 0.0, relation, is_portal: false });
        let adj = vec![
            vec![e(2, 0)], vec![], vec![e(0, 0)],
            vec![e(0, 0), e(1, 0)], vec![e(0, 0), e(1, 0), e(2, 0)], vec![e(1, 1), e(2, 1)],
        ];
        Graph::from_adjacency(6, adj, NodeProps::default()).unwrap()
    }

    fn pair(out: &[PairWeight], a: u32, b: u32) -> (f32, u32) {
        out.iter().find(|p| (p.a, p.b) == (a, b)).map_or((0.0, 0), |p| (p.weight, p.count))
    }

    #[test]
    fn rolls_evidence_up_to_member_pairs() {
        let g = graph();
        let out = aggregate(&g, &[0, 1, 2], None, None, 0);
        assert_eq!(pair(&out, 0, 1), (1.5, 2)); // node 3 in full, node 4 at half
        assert_eq!(pair(&out, 0, 2), (1.5, 2)); // the direct edge once, node 4 at half
        assert_eq!(pair(&out, 1, 2), (1.5, 2)); // node 4 at half, node 5 in full
        assert_eq!((out[0].a, out[0].b), (0, 1)); // ties sort by pair
        assert_eq!(aggregate(&g, &[0, 1, 2], None, None, 1).len(), 1);
    }

    #[test]
    fn relation_filter_and_node_weights() {
        let g = graph();
        let only_rel_1 = aggregate(&g, &[0, 1, 2], Some(&[1]), None, 0);
        assert_eq!(only_rel_1, vec![PairWeight { a: 1, b: 2, weight: 1.0, count: 1 }]);
        // node 4 counts double, node 5 not at all, and member 2 is hidden
        let w = [1.0, 1.0, 0.0, 1.0, 2.0, 0.0];
        assert_eq!(aggregate(&g, &[0, 1, 2], None, Some(&w), 0), vec![PairWeight { a: 0, b: 1, weight: 3.0, count: 2 }]);
        assert!(aggregate(&g, &[0, 99], None, None, 0).is_empty());
    }
}
