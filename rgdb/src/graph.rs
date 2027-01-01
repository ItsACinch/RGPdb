/// Core graph structures for RGDB

use crate::error::{GraphError, node_id_to_usize};

pub type NodeId = u32;
pub type RelationId = u16;
pub type RoomId = u32;

/// Maximum allowed nodes in a graph (prevents DoS)
const MAX_NODES: usize = 100_000_000;
/// Maximum allowed edges in a graph (prevents DoS)
const MAX_EDGES: usize = 1_000_000_000;

/// Per-node material properties.
#[derive(Debug, Clone, Copy)]
pub struct NodeProps {
    /// Continuation probability (per-node damping), in [0,1].
    pub reflection: f32,
    /// Exponent applied to relation-similarity (refraction sharpness).
    pub refraction_index: f32,
}

impl Default for NodeProps {
    fn default() -> Self {
        Self { reflection: 0.85, refraction_index: 1.0 }
    }
}

/// Per-edge properties.
#[derive(Debug, Clone, Copy)]
pub struct EdgeProps {
    /// Fraction of intensity lost along this edge, in [0,1].
    pub attenuation: f32,
    /// Relation type id (indexes into the RelationVocab).
    pub relation: RelationId,
    /// Whether this edge crosses a room boundary.
    pub is_portal: bool,
}

impl Default for EdgeProps {
    fn default() -> Self {
        Self { attenuation: 0.0, relation: 0, is_portal: false }
    }
}

/// Simple CSR graph layout with node + edge properties.
///
/// row_ptr[u]..row_ptr[u+1] indexes into col_idx / edge_props
///
/// # Thread Safety
/// `Graph` is `Send` but not `Sync`. Multiple threads can have their own
/// `Graph` instances, but sharing a single `Graph` across threads requires
/// external synchronization (e.g., `Arc<Mutex<Graph>>`).
#[derive(Debug, Clone)]
pub struct Graph {
    num_nodes: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<NodeId>,
    node_props: Vec<NodeProps>,
    edge_props: Vec<EdgeProps>,
    /// Room assignment for each node (room_map[node_id] = room_id)
    room_map: Vec<RoomId>,
    /// Re-emission classes (non-default; `None` = every node uses the shared vocabulary).
    emission: Option<Emission>,
}

/// Re-emission: a node of class `c > 0` with a matrix set reads `matrices[c]` (row-major `k x k`,
/// indexed `[relation arrived on][relation sent on]`) in place of the shared vocabulary's similarity.
#[derive(Debug, Clone)]
struct Emission {
    class: Vec<u16>,
    k: usize,
    matrices: Vec<Option<Vec<f32>>>,
}

impl Graph {
    /// Set a class per node (0 = default) and a `k x k` matrix for some classes (index = class id;
    /// `None` or missing = that class uses the shared vocabulary). Values are used as given.
    ///
    /// # Errors
    /// `InvalidSize` if `classes` is not one per node, a matrix is not `k*k`, or `k` does not cover
    /// every relation id on an edge.
    pub fn set_emission(
        &mut self,
        classes: Vec<u16>,
        k: usize,
        matrices: Vec<Option<Vec<f32>>>,
    ) -> Result<(), GraphError> {
        if classes.len() != self.num_nodes {
            return Err(GraphError::InvalidSize(format!(
                "classes length {} != num_nodes {}", classes.len(), self.num_nodes
            )));
        }
        if let Some(bad) = matrices.iter().flatten().find(|m| m.len() != k * k) {
            return Err(GraphError::InvalidSize(format!("class matrix has {} entries, expected {k}x{k}", bad.len())));
        }
        let graph_max = self.edge_props.iter().map(|e| e.relation as usize).max();
        if let (Some(max), true) = (graph_max, matrices.iter().any(Option::is_some)) {
            if max >= k {
                return Err(GraphError::InvalidSize(format!("class matrices cover {k} relations, the graph uses id {max}")));
            }
        }
        self.emission = Some(Emission { class: classes, k, matrices });
        Ok(())
    }

    /// The matrix node `u` re-emits by and its side `k`, or `None` when `u` uses the shared vocabulary.
    #[inline]
    pub fn emission_matrix(&self, u: NodeId) -> Option<(&[f32], usize)> {
        let e = self.emission.as_ref()?;
        let c = *e.class.get(u as usize)? as usize;
        if c == 0 {
            return None;
        }
        e.matrices.get(c)?.as_deref().map(|m| (m, e.k))
    }

    /// Similarity node `u` applies between the relation light arrived on (`None` = a seed) and the
    /// relation it leaves on: the node's class matrix if it has one, else the shared vocabulary.
    #[inline]
    pub fn hop_similarity(
        &self,
        vocab: &crate::relation::RelationVocab,
        emission: Option<(&[f32], usize)>,
        r_in: Option<RelationId>,
        r_out: RelationId,
    ) -> f32 {
        match (r_in, emission) {
            (None, _) => 1.0,
            // a relation the class matrix does not cover (a query-only relation) reads the vocabulary
            (Some(a), Some((m, k))) if (a as usize) < k && (r_out as usize) < k => m[a as usize * k + r_out as usize],
            (Some(a), _) => vocab.similarity(a, r_out),
        }
    }

    /// Create an empty graph with a fixed number of nodes.
    ///
    /// # Errors
    /// Returns `GraphError::InvalidSize` if `num_nodes` is 0 or exceeds `MAX_NODES`.
    pub fn new(num_nodes: usize) -> Result<Self, GraphError> {
        if num_nodes == 0 {
            return Err(GraphError::InvalidSize("num_nodes must be > 0".to_string()));
        }
        if num_nodes > MAX_NODES {
            return Err(GraphError::InvalidSize(format!(
                "num_nodes {} exceeds maximum {}", num_nodes, MAX_NODES
            )));
        }
        
        Ok(Self {
            num_nodes,
            row_ptr: vec![0; num_nodes + 1],
            col_idx: Vec::new(),
            node_props: vec![NodeProps::default(); num_nodes],
            edge_props: Vec::new(),
            room_map: vec![0; num_nodes], // All nodes in room 0 by default
            emission: None,
        })
    }

    /// Get the number of nodes in the graph
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Get the number of edges in the graph
    pub fn num_edges(&self) -> usize {
        self.col_idx.len()
    }

    /// Get read-only access to row pointers
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }

    /// Get read-only access to column indices
    pub fn col_idx(&self) -> &[NodeId] {
        &self.col_idx
    }

    /// Get read-only access to node properties
    pub fn node_props(&self) -> &[NodeProps] {
        &self.node_props
    }

    /// Get mutable access to node properties
    pub fn node_props_mut(&mut self) -> &mut [NodeProps] {
        &mut self.node_props
    }

    /// Get read-only access to edge properties
    pub fn edge_props(&self) -> &[EdgeProps] {
        &self.edge_props
    }

    /// Get read-only access to room map
    pub fn room_map(&self) -> &[RoomId] {
        &self.room_map
    }

    /// Set properties for a node.
    ///
    /// # Errors
    /// Returns `GraphError::InvalidNodeId` if `u` is out of bounds.
    pub fn set_node_props(&mut self, u: NodeId, props: NodeProps) -> Result<(), GraphError> {
        let idx = node_id_to_usize(u)?;
        if idx >= self.num_nodes {
            return Err(GraphError::InvalidNodeId(u, self.num_nodes));
        }
        self.node_props[idx] = props;
        Ok(())
    }

    /// Set room assignment for a node.
    ///
    /// # Errors
    /// Returns `GraphError::InvalidNodeId` if `u` is out of bounds.
    pub fn set_room(&mut self, u: NodeId, room: RoomId) -> Result<(), GraphError> {
        let idx = node_id_to_usize(u)?;
        if idx >= self.num_nodes {
            return Err(GraphError::InvalidNodeId(u, self.num_nodes));
        }
        if idx >= self.room_map.len() {
            return Err(GraphError::CorruptedStructure(format!(
                "room_map length {} < node index {}", self.room_map.len(), idx
            )));
        }
        self.room_map[idx] = room;
        Ok(())
    }

    /// Get room assignment for a node.
    ///
    /// # Errors
    /// Returns `GraphError::InvalidNodeId` if `u` is out of bounds.
    pub fn get_room(&self, u: NodeId) -> Result<RoomId, GraphError> {
        let idx = node_id_to_usize(u)?;
        if idx >= self.room_map.len() {
            return Err(GraphError::InvalidNodeId(u, self.num_nodes));
        }
        Ok(self.room_map[idx])
    }

    /// Build graph from CSR (Compressed Sparse Row) format.
    ///
    /// This is useful for reconstructing graphs from serialized data.
    ///
    /// # Errors
    /// Returns `GraphError` if:
    /// - `num_nodes` is invalid
    /// - CSR structure is invalid (row_ptr length, col_idx/edge_props mismatch, etc.)
    /// - Any node ID in edges is invalid
    pub fn from_csr(
        num_nodes: usize,
        row_ptr: Vec<usize>,
        col_idx: Vec<NodeId>,
        node_props: Vec<NodeProps>,
        edge_props: Vec<EdgeProps>,
        room_map: Vec<RoomId>,
    ) -> Result<Self, GraphError> {
        if num_nodes == 0 {
            return Err(GraphError::InvalidSize("num_nodes must be > 0".to_string()));
        }
        if row_ptr.len() != num_nodes + 1 {
            return Err(GraphError::CorruptedStructure(format!(
                "row_ptr length {} != num_nodes + 1 ({})", row_ptr.len(), num_nodes + 1
            )));
        }
        if col_idx.len() != edge_props.len() {
            return Err(GraphError::CorruptedStructure(format!(
                "col_idx length {} != edge_props length {}", col_idx.len(), edge_props.len()
            )));
        }
        if node_props.len() != num_nodes {
            return Err(GraphError::CorruptedStructure(format!(
                "node_props length {} != num_nodes {}", node_props.len(), num_nodes
            )));
        }
        if room_map.len() != num_nodes {
            return Err(GraphError::CorruptedStructure(format!(
                "room_map length {} != num_nodes {}", room_map.len(), num_nodes
            )));
        }
        
        let graph = Self {
            num_nodes,
            row_ptr,
            col_idx,
            node_props,
            edge_props,
            room_map,
            emission: None,
        };
        
        // Validate the constructed graph
        graph.validate()?;
        
        Ok(graph)
    }

    /// Build graph from adjacency list with edges (v, EdgeProps).
    ///
    /// # Errors
    /// Returns `GraphError` if:
    /// - `num_nodes` is invalid
    /// - `adj.len() != num_nodes`
    /// - Total edges exceed `MAX_EDGES`
    /// - Any node ID in edges is invalid
    pub fn from_adjacency(
        num_nodes: usize,
        adj: Vec<Vec<(NodeId, EdgeProps)>>,
        default_node_props: NodeProps,
    ) -> Result<Self, GraphError> {
        if num_nodes == 0 {
            return Err(GraphError::InvalidSize("num_nodes must be > 0".to_string()));
        }
        if num_nodes != adj.len() {
            return Err(GraphError::AdjacencyLengthMismatch(num_nodes, adj.len()));
        }
        
        // Validate total edge count
        let total_edges: usize = adj.iter().map(|v| v.len()).sum();
        if total_edges > MAX_EDGES {
            return Err(GraphError::InvalidSize(format!(
                "Total edges {} exceeds maximum {}", total_edges, MAX_EDGES
            )));
        }

        let mut row_ptr = Vec::with_capacity(num_nodes + 1);
        row_ptr.push(0);

        let mut col_idx = Vec::new();
        let mut edge_props = Vec::new();

        for (u, neighbors) in adj.iter().enumerate() {
            for (v, ep) in neighbors {
                // Validate neighbor node ID
                let v_idx = node_id_to_usize(*v)?;
                if v_idx >= num_nodes {
                    return Err(GraphError::CorruptedStructure(format!(
                        "Invalid neighbor node ID {} in adjacency list for node {}", v, u
                    )));
                }
                col_idx.push(*v);
                edge_props.push(*ep);
            }
            row_ptr.push(col_idx.len());
        }

        let node_props = vec![default_node_props; num_nodes];

        let graph = Self {
            num_nodes,
            row_ptr,
            col_idx,
            node_props,
            edge_props,
            room_map: vec![0; num_nodes],
            emission: None,
        };

        // Validate the constructed graph
        graph.validate()?;

        Ok(graph)
    }

    /// Build the graph straight from a flat edge list, `edge(&e) -> (src, dst, props)`, without
    /// per-node lists: peak memory is the caller's list plus the CSR graph. Each node keeps its
    /// out-edges in input order, so this equals `from_adjacency` over the same edges grouped by source.
    ///
    /// # Errors
    /// Returns `GraphError` if `num_nodes` is 0 or too large, there are too many edges, or an edge
    /// names a node `>= num_nodes`.
    pub fn from_edges<E>(
        num_nodes: usize,
        edges: &[E],
        edge: impl Fn(&E) -> (NodeId, NodeId, EdgeProps),
        default_node_props: NodeProps,
    ) -> Result<Self, GraphError> {
        if num_nodes == 0 || num_nodes > MAX_NODES {
            return Err(GraphError::InvalidSize(format!("num_nodes {num_nodes} not in 1..={MAX_NODES}")));
        }
        if edges.len() > MAX_EDGES {
            return Err(GraphError::InvalidSize(format!("Total edges {} exceeds maximum {}", edges.len(), MAX_EDGES)));
        }
        // Pass 1: out-degree into row_ptr[u + 1], then prefix sums: row_ptr[u] = start of u's edges.
        let mut row_ptr = vec![0usize; num_nodes + 1];
        for (i, e) in edges.iter().enumerate() {
            let (u, v, _) = edge(e);
            let (u, v) = (node_id_to_usize(u)?, node_id_to_usize(v)?);
            if u >= num_nodes || v >= num_nodes {
                return Err(GraphError::CorruptedStructure(format!(
                    "edge {i}: node out of range ({u} -> {v}, num_nodes {num_nodes})"
                )));
            }
            row_ptr[u + 1] += 1;
        }
        for u in 0..num_nodes {
            row_ptr[u + 1] += row_ptr[u];
        }
        // Pass 2: place each edge at its source's cursor (row_ptr[u] advances to the next node's start).
        let mut col_idx = vec![0 as NodeId; edges.len()];
        let mut edge_props = vec![EdgeProps::default(); edges.len()];
        for e in edges {
            let (u, v, p) = edge(e);
            let at = &mut row_ptr[u as usize];
            col_idx[*at] = v;
            edge_props[*at] = p;
            *at += 1;
        }
        // Each cursor now holds the next node's start: shift right to restore the starts.
        row_ptr.copy_within(0..num_nodes, 1);
        row_ptr[0] = 0;
        let graph = Self {
            num_nodes,
            row_ptr,
            col_idx,
            node_props: vec![default_node_props; num_nodes],
            edge_props,
            room_map: vec![0; num_nodes],
            emission: None,
        };
        graph.validate()?;
        Ok(graph)
    }

    /// Validate graph structure integrity.
    ///
    /// Checks:
    /// - CSR structure consistency
    /// - Node ID validity in edges
    /// - Room map consistency
    ///
    /// # Errors
    /// Returns `GraphError::CorruptedStructure` if any validation fails.
    pub fn validate(&self) -> Result<(), GraphError> {
        // Check row_ptr is monotonic
        for i in 0..self.num_nodes {
            if self.row_ptr[i] > self.row_ptr[i + 1] {
                return Err(GraphError::CorruptedStructure(format!(
                    "row_ptr not monotonic at index {}", i
                )));
            }
        }
        
        // Check row_ptr[0] == 0
        if self.row_ptr[0] != 0 {
            return Err(GraphError::CorruptedStructure(
                "row_ptr[0] must be 0".to_string(),
            ));
        }
        
        // Check row_ptr[num_nodes] == num_edges
        if self.row_ptr[self.num_nodes] != self.col_idx.len() {
            return Err(GraphError::CorruptedStructure(format!(
                "row_ptr[{}] = {} but col_idx.len() = {}",
                self.num_nodes, self.row_ptr[self.num_nodes], self.col_idx.len()
            )));
        }
        
        // Check all node IDs are valid
        for &node_id in &self.col_idx {
            let node_idx = node_id_to_usize(node_id)?;
            if node_idx >= self.num_nodes {
                return Err(GraphError::CorruptedStructure(format!(
                    "Invalid node ID in edge: {}", node_id
                )));
            }
        }
        
        // Check room_map consistency
        if self.room_map.len() != self.num_nodes {
            return Err(GraphError::CorruptedStructure(format!(
                "room_map length {} != num_nodes {}",
                self.room_map.len(), self.num_nodes
            )));
        }
        
        // Check edge_props length matches col_idx
        if self.edge_props.len() != self.col_idx.len() {
            return Err(GraphError::CorruptedStructure(format!(
                "edge_props length {} != col_idx length {}",
                self.edge_props.len(), self.col_idx.len()
            )));
        }
        
        Ok(())
    }

    /// Get outgoing edges of node u as (neighbor_id, &EdgeProps)
    ///
    /// # Panics
    /// Panics if `u` is out of bounds. Use `get_room()` for safe access.
    pub fn neighbors(&self, u: NodeId) -> impl Iterator<Item = (NodeId, &EdgeProps)> {
        let idx = u as usize;
        // Bounds check - in hot path, we use debug_assert for performance
        debug_assert!(idx < self.num_nodes, "Node ID {} out of bounds", u);
        debug_assert!(idx < self.row_ptr.len() - 1, "Node index {} >= row_ptr.len() - 1", idx);
        
        let start = self.row_ptr[idx];
        let end = self.row_ptr[idx + 1];
        
        // Additional bounds check
        debug_assert!(end <= self.col_idx.len(), "row_ptr[{}] = {} > col_idx.len()", idx + 1, end);
        debug_assert!(end <= self.edge_props.len(), "row_ptr[{}] = {} > edge_props.len()", idx + 1, end);
        
        self.col_idx[start..end]
            .iter()
            .copied()
            .zip(self.edge_props[start..end].iter())
    }

    /// Check if edge (u, v) exists and return its properties
    ///
    /// # Errors
    /// Returns `None` if edge doesn't exist or if `u` is out of bounds.
    pub fn get_edge(&self, u: NodeId, v: NodeId) -> Option<&EdgeProps> {
        let u_idx = match node_id_to_usize(u) {
            Ok(idx) if idx < self.num_nodes => idx,
            _ => return None,
        };
        
        if u_idx >= self.row_ptr.len() - 1 {
            return None;
        }
        
        let start = self.row_ptr[u_idx];
        let end = self.row_ptr[u_idx + 1];
        
        if end > self.col_idx.len() || end > self.edge_props.len() {
            return None;
        }
        
        for (i, &neighbor) in self.col_idx[start..end].iter().enumerate() {
            if neighbor == v {
                let edge_idx = start + i;
                if edge_idx < self.edge_props.len() {
                    return Some(&self.edge_props[edge_idx]);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ep(relation: RelationId, attenuation: f32) -> EdgeProps {
        EdgeProps { attenuation, relation, is_portal: relation % 3 == 0 }
    }

    #[test]
    fn from_edges_equals_from_adjacency_with_sources_interleaved() {
        // sources interleaved and some nodes edgeless (0, 5, 6): per-node order must follow input order
        let n = 7;
        let mut edges = Vec::new();
        let mut x: u32 = 17;
        for i in 0..200u32 {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let src = [1, 2, 3, 4][(x >> 8) as usize % 4];
            edges.push((src, (x >> 16) % n as u32, ep((i % 11) as RelationId, i as f32 / 200.0)));
        }
        let mut adj: Vec<Vec<(NodeId, EdgeProps)>> = vec![Vec::new(); n];
        for &(s, d, p) in &edges {
            adj[s as usize].push((d, p));
        }
        let a = Graph::from_adjacency(n, adj, NodeProps::default()).unwrap();
        let b = Graph::from_edges(n, &edges, |e| *e, NodeProps::default()).unwrap();
        assert_eq!(a.row_ptr(), b.row_ptr());
        assert_eq!(a.col_idx(), b.col_idx());
        let props = |g: &Graph| g.edge_props().iter().map(|p| (p.attenuation, p.relation, p.is_portal)).collect::<Vec<_>>();
        assert_eq!(props(&a), props(&b));
        assert_eq!(b.row_ptr()[1], 0); // node 0 has no edges
    }

    #[test]
    fn from_edges_rejects_out_of_range_nodes() {
        let edges = [(0u32, 3u32, ep(0, 0.0))];
        assert!(Graph::from_edges(3, &edges, |e| *e, NodeProps::default()).is_err());
        assert!(Graph::from_edges(0, &[] as &[(u32, u32, EdgeProps)], |e| *e, NodeProps::default()).is_err());
        assert_eq!(Graph::from_edges(2, &[] as &[(u32, u32, EdgeProps)], |e| *e, NodeProps::default()).unwrap().num_edges(), 0);
    }
}
