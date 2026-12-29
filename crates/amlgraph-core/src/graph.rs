//! Dual CSR + CSC directed weighted transaction multigraph engine.
//!
//! Reference: `docs/MATH_SPEC.md`, Section 1.

use std::collections::HashMap;
use std::thread;

use crate::error::{AmlgraphError, Result};
use crate::linalg::NeumaierSum;

/// External transaction record using string account identifiers.
#[derive(Debug, Clone, PartialEq)]
pub struct TransactionRecord {
    /// Originator account identifier.
    pub src_account: String,
    /// Beneficiary account identifier.
    pub dst_account: String,
    /// Strictly positive finite payment amount.
    pub amount: f64,
    /// Integer settlement timestamp (e.g., Unix epoch seconds).
    pub timestamp: i64,
}

/// Compact transaction edge using internal `0..V` vertex indices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexedTransaction {
    /// Originator vertex index.
    pub src: usize,
    /// Beneficiary vertex index.
    pub dst: usize,
    /// Strictly positive finite payment amount.
    pub amount: f64,
    /// Integer settlement timestamp.
    pub timestamp: i64,
}

/// Construction options controlling edge validation and self-loop retention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphBuildOptions {
    /// Whether self-loops (`src == dst`) are retained (`true`) or dropped (`false`).
    pub allow_self_loops: bool,
    /// Require strictly positive finite amounts (`amount > 0.0 && amount.is_finite()`).
    pub validate_positive_amounts: bool,
}

impl Default for GraphBuildOptions {
    fn default() -> Self {
        Self {
            allow_self_loops: true,
            validate_positive_amounts: true,
        }
    }
}

/// Summary statistics describing a compiled [`TransactionGraph`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraphSummary {
    /// Number of vertices $|V|$.
    pub num_vertices: usize,
    /// Number of directed multigraph edges $|E|$.
    pub num_edges: usize,
    /// Number of dangling vertices ($d^+(u) = 0$).
    pub num_dangling: usize,
    /// Number of self-loop transactions (`src == dst`).
    pub num_self_loops: usize,
    /// Total compensated transaction volume $\sum_{e \in E} w_e$.
    pub total_volume: f64,
    /// Minimum observed timestamp across all edges, if $|E| > 0$.
    pub min_timestamp: Option<i64>,
    /// Maximum observed timestamp across all edges, if $|E| > 0$.
    pub max_timestamp: Option<i64>,
}

/// Incremental builder for constructing an immutable dual CSR/CSC [`TransactionGraph`].
#[derive(Debug, Clone)]
pub struct TransactionGraphBuilder {
    options: GraphBuildOptions,
    account_ids: Vec<String>,
    account_index: HashMap<String, usize>,
    edges: Vec<IndexedTransaction>,
}

impl Default for TransactionGraphBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl TransactionGraphBuilder {
    /// Creates an empty builder with default [`GraphBuildOptions`].
    pub fn new() -> Self {
        Self::with_options(GraphBuildOptions::default())
    }

    /// Creates an empty builder with explicit [`GraphBuildOptions`].
    pub fn with_options(options: GraphBuildOptions) -> Self {
        Self {
            options,
            account_ids: Vec::new(),
            account_index: HashMap::new(),
            edges: Vec::new(),
        }
    }

    /// Creates a preallocated builder with vertex and edge capacity hints.
    pub fn with_capacity(
        vertex_capacity: usize,
        edge_capacity: usize,
        options: GraphBuildOptions,
    ) -> Self {
        Self {
            options,
            account_ids: Vec::with_capacity(vertex_capacity),
            account_index: HashMap::with_capacity(vertex_capacity),
            edges: Vec::with_capacity(edge_capacity),
        }
    }

    /// Interns an account identifier and returns its dense `0..V` vertex index.
    pub fn intern_account(&mut self, account_id: &str) -> usize {
        if let Some(&idx) = self.account_index.get(account_id) {
            return idx;
        }
        let idx = self.account_ids.len();
        let owned = account_id.to_string();
        self.account_ids.push(owned.clone());
        self.account_index.insert(owned, idx);
        idx
    }

    /// Appends a transaction specified by external account identifiers.
    pub fn add_transaction(
        &mut self,
        src_account: &str,
        dst_account: &str,
        amount: f64,
        timestamp: i64,
    ) -> Result<Option<usize>> {
        self.validate_amount(amount)?;
        let src = self.intern_account(src_account);
        let dst = self.intern_account(dst_account);
        if !self.options.allow_self_loops && src == dst {
            return Ok(None);
        }
        let edge_id = self.edges.len();
        self.edges.push(IndexedTransaction {
            src,
            dst,
            amount,
            timestamp,
        });
        Ok(Some(edge_id))
    }

    /// Appends a transaction specified by pre-interned vertex indices.
    pub fn add_indexed_transaction(
        &mut self,
        src: usize,
        dst: usize,
        amount: f64,
        timestamp: i64,
    ) -> Result<Option<usize>> {
        self.validate_amount(amount)?;
        let needed = src.max(dst).saturating_add(1);
        while self.account_ids.len() < needed {
            let idx = self.account_ids.len();
            let label = format!("acct_{idx}");
            self.account_ids.push(label.clone());
            self.account_index.insert(label, idx);
        }
        if !self.options.allow_self_loops && src == dst {
            return Ok(None);
        }
        let edge_id = self.edges.len();
        self.edges.push(IndexedTransaction {
            src,
            dst,
            amount,
            timestamp,
        });
        Ok(Some(edge_id))
    }

    /// Returns the number of staged vertices.
    pub fn num_vertices(&self) -> usize {
        self.account_ids.len()
    }

    /// Returns the number of staged transactions.
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// Compiles staged transactions into a dual CSR + CSC [`TransactionGraph`].
    pub fn build(self) -> Result<TransactionGraph> {
        compile_graph(self.account_ids, self.account_index, self.edges)
    }

    fn validate_amount(&self, amount: f64) -> Result<()> {
        if !amount.is_finite() {
            return Err(AmlgraphError::non_finite("transaction amount"));
        }
        if self.options.validate_positive_amounts && amount <= 0.0 {
            return Err(AmlgraphError::invalid_param(
                "amount",
                "transaction amount must be strictly positive",
            ));
        }
        Ok(())
    }
}

/// Immutable dual CSR + CSC directed weighted transaction multigraph.
///
/// Outgoing (`out_*`) and incoming (`in_*`) adjacency slices per vertex are canonically sorted
/// by `(timestamp, neighbor, edge_id)` to enable exact $O(V + E)$ temporal window scans,
/// binary-searched causal DFS, and deterministic pull-based parallel SpMV.
#[derive(Debug, Clone)]
pub struct TransactionGraph {
    account_ids: Vec<String>,
    account_index: HashMap<String, usize>,
    edge_src: Vec<usize>,
    edge_dst: Vec<usize>,
    edge_amount: Vec<f64>,
    edge_timestamp: Vec<i64>,
    out_offsets: Vec<usize>,
    out_targets: Vec<usize>,
    out_edge_ids: Vec<usize>,
    in_offsets: Vec<usize>,
    in_sources: Vec<usize>,
    in_edge_ids: Vec<usize>,
    out_weights: Vec<f64>,
    in_weights: Vec<f64>,
    dangling_nodes: Vec<usize>,
}

impl TransactionGraph {
    /// Builds a [`TransactionGraph`] directly from external [`TransactionRecord`] entries.
    pub fn from_records(records: &[TransactionRecord], options: GraphBuildOptions) -> Result<Self> {
        let mut builder = TransactionGraphBuilder::with_options(options);
        for rec in records {
            let _ = builder.add_transaction(
                &rec.src_account,
                &rec.dst_account,
                rec.amount,
                rec.timestamp,
            )?;
        }
        builder.build()
    }

    /// Builds a [`TransactionGraph`] from dense `0..num_vertices` indexed edges.
    pub fn from_indexed_edges(
        num_vertices: usize,
        edges: &[IndexedTransaction],
        options: GraphBuildOptions,
    ) -> Result<Self> {
        let mut filtered = Vec::with_capacity(edges.len());
        for edge in edges {
            if edge.src >= num_vertices {
                return Err(AmlgraphError::IndexOutOfBounds {
                    index: edge.src,
                    len: num_vertices,
                    context: "edge.src".to_string(),
                });
            }
            if edge.dst >= num_vertices {
                return Err(AmlgraphError::IndexOutOfBounds {
                    index: edge.dst,
                    len: num_vertices,
                    context: "edge.dst".to_string(),
                });
            }
            if !edge.amount.is_finite() {
                return Err(AmlgraphError::non_finite("transaction amount"));
            }
            if options.validate_positive_amounts && edge.amount <= 0.0 {
                return Err(AmlgraphError::invalid_param(
                    "amount",
                    "transaction amount must be strictly positive",
                ));
            }
            if !options.allow_self_loops && edge.src == edge.dst {
                continue;
            }
            filtered.push(*edge);
        }

        let mut account_ids = Vec::with_capacity(num_vertices);
        let mut account_index = HashMap::with_capacity(num_vertices);
        for i in 0..num_vertices {
            let label = format!("acct_{i}");
            account_ids.push(label.clone());
            account_index.insert(label, i);
        }

        compile_graph(account_ids, account_index, filtered)
    }

    /// Returns the number of accounts $|V|$.
    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.account_ids.len()
    }

    /// Returns the number of directed transactions $|E|$.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.edge_src.len()
    }

    /// Looks up the external account identifier for `vertex`.
    #[inline]
    pub fn account_id(&self, vertex: usize) -> Option<&str> {
        self.account_ids.get(vertex).map(String::as_str)
    }

    /// Looks up the dense vertex index for an external account identifier.
    #[inline]
    pub fn vertex_id(&self, account_id: &str) -> Option<usize> {
        self.account_index.get(account_id).copied()
    }

    /// Returns the multigraph out-degree $d^+(u)$.
    #[inline]
    pub fn out_degree(&self, vertex: usize) -> Result<usize> {
        let (start, end) = self.out_range(vertex)?;
        Ok(end - start)
    }

    /// Returns the multigraph in-degree $d^-(v)$.
    #[inline]
    pub fn in_degree(&self, vertex: usize) -> Result<usize> {
        let (start, end) = self.in_range(vertex)?;
        Ok(end - start)
    }

    /// Returns the compensated total outgoing volume $s^+(u)$.
    #[inline]
    pub fn out_weight(&self, vertex: usize) -> Result<f64> {
        self.out_weights
            .get(vertex)
            .copied()
            .ok_or_else(|| AmlgraphError::IndexOutOfBounds {
                index: vertex,
                len: self.num_vertices(),
                context: "vertex".to_string(),
            })
    }

    /// Returns the compensated total incoming volume $s^-(v)$.
    #[inline]
    pub fn in_weight(&self, vertex: usize) -> Result<f64> {
        self.in_weights
            .get(vertex)
            .copied()
            .ok_or_else(|| AmlgraphError::IndexOutOfBounds {
                index: vertex,
                len: self.num_vertices(),
                context: "vertex".to_string(),
            })
    }

    /// Returns the CSR outgoing neighbor slice for `vertex`, ordered by `(timestamp, dst, edge_id)`.
    #[inline]
    pub fn out_targets(&self, vertex: usize) -> Result<&[usize]> {
        let (start, end) = self.out_range(vertex)?;
        Ok(&self.out_targets[start..end])
    }

    /// Returns the CSR outgoing edge-ID slice for `vertex`, ordered by `(timestamp, dst, edge_id)`.
    #[inline]
    pub fn out_edge_ids(&self, vertex: usize) -> Result<&[usize]> {
        let (start, end) = self.out_range(vertex)?;
        Ok(&self.out_edge_ids[start..end])
    }

    /// Returns the CSC incoming neighbor slice for `vertex`, ordered by `(timestamp, src, edge_id)`.
    #[inline]
    pub fn in_sources(&self, vertex: usize) -> Result<&[usize]> {
        let (start, end) = self.in_range(vertex)?;
        Ok(&self.in_sources[start..end])
    }

    /// Returns the CSC incoming edge-ID slice for `vertex`, ordered by `(timestamp, src, edge_id)`.
    #[inline]
    pub fn in_edge_ids(&self, vertex: usize) -> Result<&[usize]> {
        let (start, end) = self.in_range(vertex)?;
        Ok(&self.in_edge_ids[start..end])
    }

    /// Returns the originator vertex for `edge_id`.
    #[inline]
    pub fn edge_src(&self, edge_id: usize) -> Result<usize> {
        self.edge_src
            .get(edge_id)
            .copied()
            .ok_or_else(|| AmlgraphError::IndexOutOfBounds {
                index: edge_id,
                len: self.num_edges(),
                context: "edge".to_string(),
            })
    }

    /// Returns the beneficiary vertex for `edge_id`.
    #[inline]
    pub fn edge_dst(&self, edge_id: usize) -> Result<usize> {
        self.edge_dst
            .get(edge_id)
            .copied()
            .ok_or_else(|| AmlgraphError::IndexOutOfBounds {
                index: edge_id,
                len: self.num_edges(),
                context: "edge".to_string(),
            })
    }

    /// Returns the payment amount $w_e$ for `edge_id`.
    #[inline]
    pub fn edge_amount(&self, edge_id: usize) -> Result<f64> {
        self.edge_amount
            .get(edge_id)
            .copied()
            .ok_or_else(|| AmlgraphError::IndexOutOfBounds {
                index: edge_id,
                len: self.num_edges(),
                context: "edge".to_string(),
            })
    }

    /// Returns the settlement timestamp $t_e$ for `edge_id`.
    #[inline]
    pub fn edge_timestamp(&self, edge_id: usize) -> Result<i64> {
        self.edge_timestamp
            .get(edge_id)
            .copied()
            .ok_or_else(|| AmlgraphError::IndexOutOfBounds {
                index: edge_id,
                len: self.num_edges(),
                context: "edge".to_string(),
            })
    }

    /// Returns the slice of all edge amounts across the multigraph.
    #[inline]
    pub fn all_amounts(&self) -> &[f64] {
        &self.edge_amount
    }

    /// Returns the slice of all edge settlement timestamps across the multigraph.
    #[inline]
    pub fn all_timestamps(&self) -> &[i64] {
        &self.edge_timestamp
    }

    /// Returns the slice of dangling vertices ($d^+(u) = 0$).
    #[inline]
    pub fn dangling_nodes(&self) -> &[usize] {
        &self.dangling_nodes
    }

    #[inline]
    pub(crate) fn edge_src_slice(&self) -> &[usize] {
        &self.edge_src
    }

    #[inline]
    pub(crate) fn edge_dst_slice(&self) -> &[usize] {
        &self.edge_dst
    }

    #[inline]
    pub(crate) fn out_offsets_slice(&self) -> &[usize] {
        &self.out_offsets
    }

    #[inline]
    pub(crate) fn out_targets_slice(&self) -> &[usize] {
        &self.out_targets
    }

    #[inline]
    pub(crate) fn out_edge_ids_slice(&self) -> &[usize] {
        &self.out_edge_ids
    }

    #[inline]
    pub(crate) fn in_offsets_slice(&self) -> &[usize] {
        &self.in_offsets
    }

    #[inline]
    pub(crate) fn in_sources_slice(&self) -> &[usize] {
        &self.in_sources
    }

    #[inline]
    pub(crate) fn in_edge_ids_slice(&self) -> &[usize] {
        &self.in_edge_ids
    }

    #[inline]
    pub(crate) fn out_weights_slice(&self) -> &[f64] {
        &self.out_weights
    }

    #[inline]
    pub(crate) fn in_weights_slice(&self) -> &[f64] {
        &self.in_weights
    }

    /// Computes a [`GraphSummary`] over the compiled multigraph.
    pub fn summary(&self) -> Result<GraphSummary> {
        let mut num_self_loops = 0_usize;
        let mut vol_acc = NeumaierSum::new();
        let mut min_ts: Option<i64> = None;
        let mut max_ts: Option<i64> = None;

        for e in 0..self.num_edges() {
            if self.edge_src[e] == self.edge_dst[e] {
                num_self_loops += 1;
            }
            vol_acc.add(self.edge_amount[e]);
            let ts = self.edge_timestamp[e];
            min_ts = Some(match min_ts {
                Some(cur) => cur.min(ts),
                None => ts,
            });
            max_ts = Some(match max_ts {
                Some(cur) => cur.max(ts),
                None => ts,
            });
        }

        Ok(GraphSummary {
            num_vertices: self.num_vertices(),
            num_edges: self.num_edges(),
            num_dangling: self.dangling_nodes.len(),
            num_self_loops,
            total_volume: vol_acc.total(),
            min_timestamp: min_ts,
            max_timestamp: max_ts,
        })
    }

    #[inline]
    fn out_range(&self, vertex: usize) -> Result<(usize, usize)> {
        if vertex >= self.num_vertices() {
            return Err(AmlgraphError::IndexOutOfBounds {
                index: vertex,
                len: self.num_vertices(),
                context: "vertex".to_string(),
            });
        }
        Ok((self.out_offsets[vertex], self.out_offsets[vertex + 1]))
    }

    #[inline]
    fn in_range(&self, vertex: usize) -> Result<(usize, usize)> {
        if vertex >= self.num_vertices() {
            return Err(AmlgraphError::IndexOutOfBounds {
                index: vertex,
                len: self.num_vertices(),
                context: "vertex".to_string(),
            });
        }
        Ok((self.in_offsets[vertex], self.in_offsets[vertex + 1]))
    }
}

/// Compiles validated dense vertices and edges into a canonical dual CSR/CSC [`TransactionGraph`].
fn compile_graph(
    account_ids: Vec<String>,
    account_index: HashMap<String, usize>,
    edges: Vec<IndexedTransaction>,
) -> Result<TransactionGraph> {
    let n = account_ids.len();
    let m = edges.len();

    let mut edge_src = Vec::with_capacity(m);
    let mut edge_dst = Vec::with_capacity(m);
    let mut edge_amount = Vec::with_capacity(m);
    let mut edge_timestamp = Vec::with_capacity(m);

    let mut out_deg = vec![0_usize; n];
    let mut in_deg = vec![0_usize; n];
    let mut out_weight_acc = vec![NeumaierSum::new(); n];
    let mut in_weight_acc = vec![NeumaierSum::new(); n];

    for e in edges {
        edge_src.push(e.src);
        edge_dst.push(e.dst);
        edge_amount.push(e.amount);
        edge_timestamp.push(e.timestamp);

        out_deg[e.src] += 1;
        in_deg[e.dst] += 1;
        out_weight_acc[e.src].add(e.amount);
        in_weight_acc[e.dst].add(e.amount);
    }

    let mut out_offsets = Vec::with_capacity(n + 1);
    let mut in_offsets = Vec::with_capacity(n + 1);
    out_offsets.push(0);
    in_offsets.push(0);
    for u in 0..n {
        out_offsets.push(out_offsets[u] + out_deg[u]);
        in_offsets.push(in_offsets[u] + in_deg[u]);
    }

    let mut out_edge_ids = vec![0_usize; m];
    let mut in_edge_ids = vec![0_usize; m];
    let mut out_cursor = out_offsets[..n].to_vec();
    let mut in_cursor = in_offsets[..n].to_vec();

    for eid in 0..m {
        let u = edge_src[eid];
        let v = edge_dst[eid];
        let o_pos = out_cursor[u];
        out_edge_ids[o_pos] = eid;
        out_cursor[u] = o_pos + 1;

        let i_pos = in_cursor[v];
        in_edge_ids[i_pos] = eid;
        in_cursor[v] = i_pos + 1;
    }

    let mut out_targets = vec![0_usize; m];
    let mut in_sources = vec![0_usize; m];
    let mut dangling_nodes = Vec::new();
    for u in 0..n {
        if out_offsets[u] == out_offsets[u + 1] {
            dangling_nodes.push(u);
        }
    }

    let threads = if n >= 8_192 && m >= 32_768 {
        thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(16)
    } else {
        1
    };

    if threads <= 1 {
        sort_incidence_range(
            0,
            n,
            0,
            &out_offsets,
            &mut out_edge_ids,
            &mut out_targets,
            &edge_timestamp,
            &edge_dst,
        );
        sort_incidence_range(
            0,
            n,
            0,
            &in_offsets,
            &mut in_edge_ids,
            &mut in_sources,
            &edge_timestamp,
            &edge_src,
        );
    } else {
        let v_chunk = n.div_ceil(threads);
        thread::scope(|scope| {
            let mut rem_out_eids: &mut [usize] = &mut out_edge_ids;
            let mut rem_out_tgts: &mut [usize] = &mut out_targets;
            let mut u_start = 0_usize;
            while u_start < n {
                let u_end = (u_start + v_chunk).min(n);
                let e_start = out_offsets[u_start];
                let e_len = out_offsets[u_end] - e_start;
                let (eids_part, next_eids) = rem_out_eids.split_at_mut(e_len);
                let (tgts_part, next_tgts) = rem_out_tgts.split_at_mut(e_len);
                rem_out_eids = next_eids;
                rem_out_tgts = next_tgts;
                let offsets_ref = &out_offsets;
                let ts_ref = &edge_timestamp;
                let dst_ref = &edge_dst;
                scope.spawn(move || {
                    sort_incidence_range(
                        u_start,
                        u_end,
                        e_start,
                        offsets_ref,
                        eids_part,
                        tgts_part,
                        ts_ref,
                        dst_ref,
                    );
                });
                u_start = u_end;
            }

            let mut rem_in_eids: &mut [usize] = &mut in_edge_ids;
            let mut rem_in_srcs: &mut [usize] = &mut in_sources;
            let mut v_start = 0_usize;
            while v_start < n {
                let v_end = (v_start + v_chunk).min(n);
                let e_start = in_offsets[v_start];
                let e_len = in_offsets[v_end] - e_start;
                let (eids_part, next_eids) = rem_in_eids.split_at_mut(e_len);
                let (srcs_part, next_srcs) = rem_in_srcs.split_at_mut(e_len);
                rem_in_eids = next_eids;
                rem_in_srcs = next_srcs;
                let offsets_ref = &in_offsets;
                let ts_ref = &edge_timestamp;
                let src_ref = &edge_src;
                scope.spawn(move || {
                    sort_incidence_range(
                        v_start,
                        v_end,
                        e_start,
                        offsets_ref,
                        eids_part,
                        srcs_part,
                        ts_ref,
                        src_ref,
                    );
                });
                v_start = v_end;
            }
        });
    }

    let out_weights = out_weight_acc.into_iter().map(|acc| acc.total()).collect();
    let in_weights = in_weight_acc.into_iter().map(|acc| acc.total()).collect();

    Ok(TransactionGraph {
        account_ids,
        account_index,
        edge_src,
        edge_dst,
        edge_amount,
        edge_timestamp,
        out_offsets,
        out_targets,
        out_edge_ids,
        in_offsets,
        in_sources,
        in_edge_ids,
        out_weights,
        in_weights,
        dangling_nodes,
    })
}

#[allow(clippy::too_many_arguments)]
fn sort_incidence_range(
    v_start: usize,
    v_end: usize,
    edge_base: usize,
    offsets: &[usize],
    edge_ids_part: &mut [usize],
    neighbors_part: &mut [usize],
    edge_timestamp: &[i64],
    edge_neighbor: &[usize],
) {
    for v in v_start..v_end {
        let start = offsets[v] - edge_base;
        let end = offsets[v + 1] - edge_base;
        if start < end {
            let slice = &mut edge_ids_part[start..end];
            if slice.len() > 1
                && !slice.is_sorted_by_key(|&eid| (edge_timestamp[eid], edge_neighbor[eid], eid))
            {
                slice.sort_unstable_by_key(|&eid| (edge_timestamp[eid], edge_neighbor[eid], eid));
            }
            for idx in start..end {
                neighbors_part[idx] = edge_neighbor[edge_ids_part[idx]];
            }
        }
    }
}
