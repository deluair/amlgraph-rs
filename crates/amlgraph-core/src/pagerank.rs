//! Sparse power-iteration PageRank and Personalized PageRank (PPR) risk propagation.
//!
//! Reference: `docs/MATH_SPEC.md`, Section 4; Page et al. (1999); Haveliwala (2002).

use std::cmp::Ordering;
use std::thread;

use crate::error::{AmlgraphError, Result};
use crate::graph::TransactionGraph;
use crate::linalg::NeumaierSum;

/// Fixed block granularity for thread-invariant parallel vector normalization and $L_1$ residuals.
const NORM_BLOCK_SIZE: usize = 4096;

/// Transition probability construction rule over the transaction multigraph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgeWeightMode {
    /// Edge transition weights proportional to total payment volume $W_{uv} = \sum_{e: u \to v} w_e$.
    AmountWeighted,
    /// Unweighted multigraph transitions proportional to edge multiplicity $|E(u, v)|$.
    UnweightedMultigraph,
    /// Collapsed simple directed graph transitions (parallel edges merged to weight 1).
    UnweightedSimple,
}

/// Dangling-node probability mass redistribution policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DanglingPolicy {
    /// Redistribute dangling mass according to the personalization vector $\mathbf{v}$
    /// (matches NetworkX `pagerank` default semantics).
    Personalization,
    /// Redistribute dangling mass uniformly $\frac{1}{n}\mathbf{1}$ across all accounts.
    Uniform,
}

/// Configuration for sparse power-iteration PageRank and Personalized PageRank.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageRankConfig {
    /// Damping factor $\alpha \in (0, 1)$ (default `0.85`).
    pub damping: f64,
    /// $L_1$ step residual stopping tolerance $\varepsilon$ (default `1e-12`, guaranteeing
    /// true fixed-point error $\le \frac{\alpha}{1-\alpha}\varepsilon < 6 \times 10^{-12} \ll 10^{-10}$).
    pub tolerance: f64,
    /// Maximum number of power iterations (default `500`).
    pub max_iterations: usize,
    /// Edge weighting convention for constructing the transition matrix $\mathbf{P}$.
    pub weight_mode: EdgeWeightMode,
    /// Dangling-node redistribution distribution $\mathbf{d}$.
    pub dangling_policy: DanglingPolicy,
    /// Worker thread count (`0` = automatically use available hardware parallelism).
    pub num_threads: usize,
}

impl Default for PageRankConfig {
    fn default() -> Self {
        Self {
            damping: 0.85,
            tolerance: 1.0e-12,
            max_iterations: 500,
            weight_mode: EdgeWeightMode::AmountWeighted,
            dangling_policy: DanglingPolicy::Personalization,
            num_threads: 0,
        }
    }
}

impl PageRankConfig {
    /// Validates damping factor, convergence tolerance, and iteration cap.
    pub fn validate(&self) -> Result<()> {
        if !self.damping.is_finite() || self.damping <= 0.0 || self.damping >= 1.0 {
            return Err(AmlgraphError::invalid_param(
                "damping",
                "damping factor alpha must lie strictly in (0, 1)",
            ));
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(AmlgraphError::invalid_param(
                "tolerance",
                "convergence tolerance must be finite and strictly positive",
            ));
        }
        if self.max_iterations == 0 {
            return Err(AmlgraphError::invalid_param(
                "max_iterations",
                "must be >= 1",
            ));
        }
        Ok(())
    }
}

/// A flagged seed account with positive risk weight for Personalized PageRank propagation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PprSeed {
    /// Seed vertex index in `0..V`.
    pub vertex: usize,
    /// Strictly positive unnormalized seed weight $\omega_k$.
    pub weight: f64,
}

/// Output of sparse PageRank or Personalized PageRank power iteration.
#[derive(Debug, Clone, PartialEq)]
pub struct PageRankResult {
    /// Stationary probability / risk vector $\mathbf{r} \in \Delta^{V-1}$ summing to `1.0`.
    pub scores: Vec<f64>,
    /// Number of power iterations performed.
    pub iterations: usize,
    /// Final step $L_1$ residual $\|\mathbf{r}^{(t)} - \mathbf{r}^{(t-1)}\|_1$.
    pub residual_l1: f64,
    /// Guaranteed Banach upper bound on true fixed-point error $\frac{\alpha}{1-\alpha}\Delta^{(t)}$.
    pub error_bound_l1: f64,
    /// `true` iff `residual_l1 <= tolerance` within `max_iterations`.
    pub converged: bool,
    /// Stationary probability mass resting on dangling vertices $\sum_{u \in \mathcal{D}} r_u$.
    pub dangling_mass: f64,
}

impl PageRankResult {
    /// Returns the top `k` accounts ranked deterministically by `(score desc, vertex asc)`.
    pub fn top_k(&self, k: usize) -> Vec<(usize, f64)> {
        if k == 0 || self.scores.is_empty() {
            return Vec::new();
        }
        let mut pairs: Vec<(usize, f64)> = self.scores.iter().copied().enumerate().collect();
        let cmp =
            |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        if k < pairs.len() {
            let _ = pairs.select_nth_unstable_by(k, cmp);
            pairs.truncate(k);
        }
        pairs.sort_by(cmp);
        pairs
    }

    /// Returns the highest-ranked `(vertex, score)` pair, if non-empty.
    pub fn argmax(&self) -> Option<(usize, f64)> {
        self.scores
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| match a.1.total_cmp(&b.1) {
                Ordering::Equal => b.0.cmp(&a.0),
                other => other,
            })
    }
}

#[derive(Clone, Copy)]
enum TeleportDist<'a> {
    Uniform(f64),
    Custom(&'a [f64]),
}

/// Pre-collapsed CSC stochastic transition matrix $\mathbf{P}^\top$ reusable across multiple
/// PageRank and Personalized PageRank queries on the same graph without rebuilding CSC.
#[derive(Debug, Clone)]
pub struct PreparedPageRankGraph {
    num_vertices: usize,
    weight_mode: EdgeWeightMode,
    csc: CollapsedCscTransition,
}

impl PreparedPageRankGraph {
    /// Collapses parallel edges and normalizes outgoing transition probabilities once for `graph`.
    pub fn prepare(
        graph: &TransactionGraph,
        weight_mode: EdgeWeightMode,
        num_threads: usize,
    ) -> Result<Self> {
        let n = graph.num_vertices();
        if n == 0 {
            return Err(AmlgraphError::EmptyGraph {
                context: "PreparedPageRankGraph::prepare".to_string(),
            });
        }
        let csc = build_collapsed_csc(graph, weight_mode, num_threads)?;
        Ok(Self {
            num_vertices: n,
            weight_mode,
            csc,
        })
    }

    /// Computes global PageRank using the pre-collapsed transition matrix.
    pub fn pagerank(&self, config: &PageRankConfig) -> Result<PageRankResult> {
        config.validate()?;
        if config.weight_mode != self.weight_mode {
            return Err(AmlgraphError::invalid_param(
                "weight_mode",
                "PageRankConfig weight_mode must match PreparedPageRankGraph weight_mode",
            ));
        }
        let inv_n = 1.0 / (self.num_vertices as f64);
        solve_power_iteration_csc(
            self.num_vertices,
            &self.csc,
            TeleportDist::Uniform(inv_n),
            TeleportDist::Uniform(inv_n),
            config,
        )
    }

    /// Computes Personalized PageRank risk propagation using the pre-collapsed transition matrix.
    pub fn personalized_pagerank(
        &self,
        seeds: &[PprSeed],
        config: &PageRankConfig,
    ) -> Result<PageRankResult> {
        config.validate()?;
        if config.weight_mode != self.weight_mode {
            return Err(AmlgraphError::invalid_param(
                "weight_mode",
                "PageRankConfig weight_mode must match PreparedPageRankGraph weight_mode",
            ));
        }
        let v_vec = build_personalization_vector(self.num_vertices, seeds)?;
        let d_dist = match config.dangling_policy {
            DanglingPolicy::Personalization => TeleportDist::Custom(&v_vec),
            DanglingPolicy::Uniform => TeleportDist::Uniform(1.0 / (self.num_vertices as f64)),
        };
        solve_power_iteration_csc(
            self.num_vertices,
            &self.csc,
            TeleportDist::Custom(&v_vec),
            d_dist,
            config,
        )
    }
}

/// Sparse multi-threaded power-iteration solver for PageRank and Personalized PageRank.
#[derive(Debug, Clone, Copy, Default)]
pub struct PageRankSolver;

impl PageRankSolver {
    /// Computes global PageRank with uniform teleportation $\mathbf{v} = \frac{1}{V}\mathbf{1}$.
    pub fn pagerank(graph: &TransactionGraph, config: &PageRankConfig) -> Result<PageRankResult> {
        config.validate()?;
        let n = graph.num_vertices();
        if n == 0 {
            return Err(AmlgraphError::EmptyGraph {
                context: "PageRankSolver::pagerank".to_string(),
            });
        }
        let prepared =
            PreparedPageRankGraph::prepare(graph, config.weight_mode, config.num_threads)?;
        prepared.pagerank(config)
    }

    /// Computes Personalized PageRank risk propagation from flagged seed vertices.
    pub fn personalized_pagerank(
        graph: &TransactionGraph,
        seeds: &[PprSeed],
        config: &PageRankConfig,
    ) -> Result<PageRankResult> {
        config.validate()?;
        let n = graph.num_vertices();
        if n == 0 {
            return Err(AmlgraphError::EmptyGraph {
                context: "PageRankSolver::personalized_pagerank".to_string(),
            });
        }
        // Validate seeds before constructing the CSC transition matrix so invalid seed errors return fast.
        let v_vec = build_personalization_vector(n, seeds)?;
        let csc = build_collapsed_csc(graph, config.weight_mode, config.num_threads)?;
        let d_dist = match config.dangling_policy {
            DanglingPolicy::Personalization => TeleportDist::Custom(&v_vec),
            DanglingPolicy::Uniform => TeleportDist::Uniform(1.0 / (n as f64)),
        };
        solve_power_iteration_csc(n, &csc, TeleportDist::Custom(&v_vec), d_dist, config)
    }

    /// Convenience wrapper resolving external seed account identifiers before running PPR.
    pub fn personalized_pagerank_by_accounts(
        graph: &TransactionGraph,
        seeds: &[(&str, f64)],
        config: &PageRankConfig,
    ) -> Result<PageRankResult> {
        let mut resolved = Vec::with_capacity(seeds.len());
        for &(acct, weight) in seeds {
            let vertex = graph
                .vertex_id(acct)
                .ok_or_else(|| AmlgraphError::UnknownAccount {
                    account_id: acct.to_string(),
                })?;
            resolved.push(PprSeed { vertex, weight });
        }
        Self::personalized_pagerank(graph, &resolved, config)
    }
}

/// Normalizes PPR seeds into a unit-sum personalization vector, scaling by max weight to avoid
/// overflow/underflow on extreme positive finite seed weights.
fn build_personalization_vector(n: usize, seeds: &[PprSeed]) -> Result<Vec<f64>> {
    if seeds.is_empty() {
        return Err(AmlgraphError::EmptyInput {
            context: "PageRankSolver::personalized_pagerank seeds".to_string(),
        });
    }

    let mut max_w = 0.0_f64;
    for seed in seeds {
        if seed.vertex >= n {
            return Err(AmlgraphError::IndexOutOfBounds {
                index: seed.vertex,
                len: n,
                context: "ppr seed vertex".to_string(),
            });
        }
        if !seed.weight.is_finite() || seed.weight <= 0.0 {
            return Err(AmlgraphError::invalid_param(
                "seed.weight",
                "all PPR seed weights must be finite and strictly positive",
            ));
        }
        if seed.weight > max_w {
            max_w = seed.weight;
        }
    }

    let mut v_acc = vec![NeumaierSum::new(); n];
    let mut total_acc = NeumaierSum::new();
    for seed in seeds {
        let scaled = seed.weight / max_w;
        v_acc[seed.vertex].add(scaled);
        total_acc.add(scaled);
    }

    let total_weight = total_acc.total();
    if !total_weight.is_finite() || total_weight <= 0.0 {
        return Err(AmlgraphError::invalid_param(
            "seeds",
            "sum of PPR seed weights must be finite and strictly positive",
        ));
    }

    let mut v_vec = Vec::with_capacity(n);
    let mut norm_check = NeumaierSum::new();
    for acc in &v_acc {
        let val = acc.total() / total_weight;
        norm_check.add(val);
        v_vec.push(val);
    }
    let norm = norm_check.total();
    if norm > 0.0 {
        for val in &mut v_vec {
            *val /= norm;
        }
    }
    Ok(v_vec)
}

#[derive(Debug, Clone)]
struct CollapsedCscTransition {
    col_offsets: Vec<usize>,
    col_sources: Vec<usize>,
    col_probs: Vec<f64>,
    dangling_nodes: Vec<usize>,
}

struct CollapsedChunk {
    trip_u: Vec<usize>,
    trip_v: Vec<usize>,
    trip_p: Vec<f64>,
    dangling_nodes: Vec<usize>,
}

fn collapse_vertex_range(
    u_start: usize,
    u_end: usize,
    weight_mode: EdgeWeightMode,
    all_amounts: &[f64],
    out_offsets: &[usize],
    out_edge_ids: &[usize],
    out_targets: &[usize],
) -> CollapsedChunk {
    let est_edges = out_offsets[u_end] - out_offsets[u_start];
    let mut trip_u: Vec<usize> = Vec::with_capacity(est_edges);
    let mut trip_v: Vec<usize> = Vec::with_capacity(est_edges);
    let mut trip_p: Vec<f64> = Vec::with_capacity(est_edges);
    let mut dangling_nodes = Vec::new();
    let mut row_buf: Vec<(usize, f64)> = Vec::new();
    let mut merged: Vec<(usize, f64)> = Vec::new();

    for u in u_start..u_end {
        let start = out_offsets[u];
        let end = out_offsets[u + 1];
        let deg = end - start;
        if deg == 0 {
            dangling_nodes.push(u);
            continue;
        }

        // Fast path for degree-1 vertices (common in sparse retail/vendor graphs).
        if deg == 1 {
            let dst = out_targets[start];
            let w = match weight_mode {
                EdgeWeightMode::AmountWeighted => all_amounts[out_edge_ids[start]],
                EdgeWeightMode::UnweightedMultigraph | EdgeWeightMode::UnweightedSimple => 1.0,
            };
            if w > 0.0 {
                trip_u.push(u);
                trip_v.push(dst);
                trip_p.push(1.0);
            } else {
                dangling_nodes.push(u);
            }
            continue;
        }

        let out_eids = &out_edge_ids[start..end];
        let out_dsts = &out_targets[start..end];

        row_buf.clear();
        for (&eid, &dst) in out_eids.iter().zip(out_dsts.iter()) {
            let w = match weight_mode {
                EdgeWeightMode::AmountWeighted => all_amounts[eid],
                EdgeWeightMode::UnweightedMultigraph | EdgeWeightMode::UnweightedSimple => 1.0,
            };
            row_buf.push((dst, w));
        }
        row_buf.sort_unstable_by_key(|&(dst, _)| dst);

        merged.clear();
        let mut row_sum_acc = NeumaierSum::new();
        let mut max_edge_w = 0.0_f64;
        for &(_, w) in &row_buf {
            if w > max_edge_w {
                max_edge_w = w;
            }
        }
        let scale_row = max_edge_w > 1.0e290 || (max_edge_w > 0.0 && max_edge_w < 1.0e-290);
        let mut i = 0_usize;
        while i < row_buf.len() {
            let dst = row_buf[i].0;
            let mut pair_acc = NeumaierSum::new();
            let mut count = 0_usize;
            while i < row_buf.len() && row_buf[i].0 == dst {
                let w_val = if scale_row {
                    row_buf[i].1 / max_edge_w
                } else {
                    row_buf[i].1
                };
                pair_acc.add(w_val);
                count += 1;
                i += 1;
            }
            let pair_weight = match weight_mode {
                EdgeWeightMode::AmountWeighted => pair_acc.total(),
                EdgeWeightMode::UnweightedMultigraph => count as f64,
                EdgeWeightMode::UnweightedSimple => 1.0,
            };
            if pair_weight > 0.0 {
                row_sum_acc.add(pair_weight);
                merged.push((dst, pair_weight));
            }
        }

        let row_sum = row_sum_acc.total();
        if row_sum <= 0.0 || !row_sum.is_finite() {
            dangling_nodes.push(u);
            continue;
        }
        for &(dst, w) in &merged {
            trip_u.push(u);
            trip_v.push(dst);
            trip_p.push(w / row_sum);
        }
    }

    CollapsedChunk {
        trip_u,
        trip_v,
        trip_p,
        dangling_nodes,
    }
}

fn build_collapsed_csc(
    graph: &TransactionGraph,
    weight_mode: EdgeWeightMode,
    requested_threads: usize,
) -> Result<CollapsedCscTransition> {
    let n = graph.num_vertices();
    let m = graph.num_edges();
    let all_amounts = graph.all_amounts();
    let out_offsets = graph.out_offsets_slice();
    let out_edge_ids = graph.out_edge_ids_slice();
    let out_targets = graph.out_targets_slice();

    let threads = if n >= 4096 && m >= 16_384 {
        resolve_threads(requested_threads, n, m)
    } else {
        1
    };

    let mut in_deg = vec![0_usize; n];
    let chunks: Vec<CollapsedChunk> = if threads <= 1 {
        vec![collapse_vertex_range(
            0,
            n,
            weight_mode,
            all_amounts,
            out_offsets,
            out_edge_ids,
            out_targets,
        )]
    } else {
        let ranges = compute_work_balanced_ranges(out_offsets, threads);
        thread::scope(|scope| -> Result<Vec<CollapsedChunk>> {
            let mut handles = Vec::with_capacity(ranges.len());
            for &(u_start, u_end) in &ranges {
                handles.push(scope.spawn(move || {
                    collapse_vertex_range(
                        u_start,
                        u_end,
                        weight_mode,
                        all_amounts,
                        out_offsets,
                        out_edge_ids,
                        out_targets,
                    )
                }));
            }
            let mut parts = Vec::with_capacity(handles.len());
            for h in handles {
                let part = h.join().map_err(|_| AmlgraphError::IoError {
                    context: "PageRankSolver::build_collapsed_csc".to_string(),
                    message: "worker thread terminated unexpectedly".to_string(),
                })?;
                parts.push(part);
            }
            Ok(parts)
        })?
    };

    let mut nnz = 0_usize;
    let mut dangling_cap = 0_usize;
    for chunk in &chunks {
        nnz += chunk.trip_v.len();
        dangling_cap += chunk.dangling_nodes.len();
        for &v in &chunk.trip_v {
            in_deg[v] += 1;
        }
    }

    let mut col_offsets = Vec::with_capacity(n + 1);
    col_offsets.push(0);
    for v in 0..n {
        col_offsets.push(col_offsets[v] + in_deg[v]);
    }

    let mut col_sources = vec![0_usize; nnz];
    let mut col_probs = vec![0.0_f64; nnz];
    let mut cursor = col_offsets[..n].to_vec();
    let mut dangling_nodes = Vec::with_capacity(dangling_cap);

    // Chunks are ordered ascending by `u`, and within each chunk triplets are ascending by `u`,
    // guaranteeing each CSC column is sorted ascending by `u` for bit-identical pull-SpMV sums.
    for chunk in chunks {
        dangling_nodes.extend(chunk.dangling_nodes);
        for idx in 0..chunk.trip_u.len() {
            let v = chunk.trip_v[idx];
            let pos = cursor[v];
            col_sources[pos] = chunk.trip_u[idx];
            col_probs[pos] = chunk.trip_p[idx];
            cursor[v] = pos + 1;
        }
    }

    Ok(CollapsedCscTransition {
        col_offsets,
        col_sources,
        col_probs,
        dangling_nodes,
    })
}

fn resolve_threads(requested: usize, n: usize, nnz: usize) -> usize {
    if n < 2048 || nnz < 8192 {
        return 1;
    }
    let avail = if requested == 0 {
        thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    } else {
        requested
    };
    avail.max(1).min(n)
}

/// Computes work-balanced contiguous vertex ranges `(v_start, v_end)` so each worker thread
/// receives approximately `(nnz + n) / num_threads` CSR/CSC incidence work even on power-law hubs.
fn compute_work_balanced_ranges(col_offsets: &[usize], num_threads: usize) -> Vec<(usize, usize)> {
    let n = col_offsets.len().saturating_sub(1);
    if num_threads <= 1 || n == 0 {
        return vec![(0, n)];
    }
    let total_work = col_offsets[n] + n;
    let mut ranges = Vec::with_capacity(num_threads);
    let mut prev = 0_usize;
    for t in 1..num_threads {
        let target_work = (total_work * t) / num_threads;
        // Binary search smallest vertex `v >= prev` with `col_offsets[v] + v >= target_work`.
        let mut lo = prev;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if col_offsets[mid] + mid < target_work {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo > prev {
            ranges.push((prev, lo));
            prev = lo;
        }
    }
    if prev < n {
        ranges.push((prev, n));
    }
    ranges
}

fn solve_power_iteration_csc(
    n: usize,
    csc: &CollapsedCscTransition,
    v_dist: TeleportDist<'_>,
    d_dist: TeleportDist<'_>,
    config: &PageRankConfig,
) -> Result<PageRankResult> {
    let alpha = config.damping;
    let one_minus_alpha = 1.0 - alpha;
    let contraction_factor = alpha / one_minus_alpha;

    let num_threads = resolve_threads(config.num_threads, n, csc.col_sources.len());
    let spmv_ranges = compute_work_balanced_ranges(&csc.col_offsets, num_threads);

    let mut r_curr = match v_dist {
        TeleportDist::Uniform(inv_n) => vec![inv_n; n],
        TeleportDist::Custom(v_vec) => v_vec.to_vec(),
    };
    let mut r_next = vec![0.0_f64; n];

    let mut dangling_mass = sum_indexed_4x(&r_curr, &csc.dangling_nodes);

    let num_norm_blocks = n.div_ceil(NORM_BLOCK_SIZE);
    let mut block_sums = vec![NeumaierSum::new(); num_norm_blocks];

    let mut iterations = 0_usize;
    let mut residual_l1 = f64::INFINITY;
    let mut converged = false;

    for iter in 1..=config.max_iterations {
        iterations = iter;
        let alpha_dangling = alpha * dangling_mass;

        if spmv_ranges.len() <= 1 {
            pull_spmv_chunk(
                0,
                &mut r_next,
                &r_curr,
                csc,
                v_dist,
                d_dist,
                alpha,
                alpha_dangling,
                one_minus_alpha,
            );
        } else {
            let r_curr_ref: &[f64] = &r_curr;
            let csc_ref = csc;
            thread::scope(|scope| {
                let mut rem_out: &mut [f64] = &mut r_next;
                for &(start, end) in &spmv_ranges {
                    let len = end - start;
                    let (chunk, next_rem) = rem_out.split_at_mut(len);
                    rem_out = next_rem;
                    scope.spawn(move || {
                        pull_spmv_chunk(
                            start,
                            chunk,
                            r_curr_ref,
                            csc_ref,
                            v_dist,
                            d_dist,
                            alpha,
                            alpha_dangling,
                            one_minus_alpha,
                        );
                    });
                }
            });
        }

        // Thread-invariant block-parallel Neumaier L1 sum.
        compute_block_sums(&r_next, num_threads, &mut block_sums);
        let mut sum_acc = NeumaierSum::new();
        for &bs in &block_sums {
            sum_acc.merge(bs);
        }
        let sum_r = sum_acc.total();
        let scale = if sum_r > 0.0 { 1.0 / sum_r } else { 1.0 };

        // Fused thread-invariant block-parallel scaling + L1 step residual.
        scale_and_residual_blocks(&mut r_next, &r_curr, scale, num_threads, &mut block_sums);
        let mut res_acc = NeumaierSum::new();
        for &br in &block_sums {
            res_acc.merge(br);
        }
        residual_l1 = res_acc.total();

        dangling_mass = sum_indexed_4x(&r_next, &csc.dangling_nodes);

        std::mem::swap(&mut r_curr, &mut r_next);

        if residual_l1 <= config.tolerance {
            converged = true;
            break;
        }
    }

    let error_bound_l1 = contraction_factor * residual_l1;
    Ok(PageRankResult {
        scores: r_curr,
        iterations,
        residual_l1,
        error_bound_l1,
        converged,
        dangling_mass,
    })
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn pull_spmv_chunk(
    start_vertex: usize,
    out_chunk: &mut [f64],
    r_curr: &[f64],
    csc: &CollapsedCscTransition,
    v_dist: TeleportDist<'_>,
    d_dist: TeleportDist<'_>,
    alpha: f64,
    alpha_dangling: f64,
    one_minus_alpha: f64,
) {
    match (d_dist, v_dist) {
        (TeleportDist::Uniform(d_unif), TeleportDist::Uniform(v_unif)) => {
            let base_add = alpha_dangling * d_unif + one_minus_alpha * v_unif;
            for (offset, slot) in out_chunk.iter_mut().enumerate() {
                let j = start_vertex + offset;
                let col_sum = spmv_col_dot_4x(
                    &csc.col_probs[csc.col_offsets[j]..csc.col_offsets[j + 1]],
                    &csc.col_sources[csc.col_offsets[j]..csc.col_offsets[j + 1]],
                    r_curr,
                );
                *slot = alpha * col_sum + base_add;
            }
        }
        (TeleportDist::Uniform(d_unif), TeleportDist::Custom(v_vec)) => {
            let dang_add = alpha_dangling * d_unif;
            for (offset, slot) in out_chunk.iter_mut().enumerate() {
                let j = start_vertex + offset;
                let col_sum = spmv_col_dot_4x(
                    &csc.col_probs[csc.col_offsets[j]..csc.col_offsets[j + 1]],
                    &csc.col_sources[csc.col_offsets[j]..csc.col_offsets[j + 1]],
                    r_curr,
                );
                *slot = alpha * col_sum + dang_add + one_minus_alpha * v_vec[j];
            }
        }
        (TeleportDist::Custom(d_vec), TeleportDist::Custom(v_vec)) => {
            for (offset, slot) in out_chunk.iter_mut().enumerate() {
                let j = start_vertex + offset;
                let col_sum = spmv_col_dot_4x(
                    &csc.col_probs[csc.col_offsets[j]..csc.col_offsets[j + 1]],
                    &csc.col_sources[csc.col_offsets[j]..csc.col_offsets[j + 1]],
                    r_curr,
                );
                *slot = alpha * col_sum + alpha_dangling * d_vec[j] + one_minus_alpha * v_vec[j];
            }
        }
        (TeleportDist::Custom(d_vec), TeleportDist::Uniform(v_unif)) => {
            let tele_add = one_minus_alpha * v_unif;
            for (offset, slot) in out_chunk.iter_mut().enumerate() {
                let j = start_vertex + offset;
                let col_sum = spmv_col_dot_4x(
                    &csc.col_probs[csc.col_offsets[j]..csc.col_offsets[j + 1]],
                    &csc.col_sources[csc.col_offsets[j]..csc.col_offsets[j + 1]],
                    r_curr,
                );
                *slot = alpha * col_sum + alpha_dangling * d_vec[j] + tele_add;
            }
        }
    }
}

#[inline]
fn spmv_col_dot_4x(probs: &[f64], sources: &[usize], r_curr: &[f64]) -> f64 {
    if probs.len() < 4 {
        let mut acc = NeumaierSum::new();
        for (&p, &src) in probs.iter().zip(sources.iter()) {
            acc.add(p * r_curr[src]);
        }
        return acc.total();
    }

    let mut acc0 = NeumaierSum::new();
    let mut acc1 = NeumaierSum::new();
    let mut acc2 = NeumaierSum::new();
    let mut acc3 = NeumaierSum::new();

    let (p_chunks, p_rem) = probs.as_chunks::<4>();
    let (s_chunks, s_rem) = sources.as_chunks::<4>();

    for (pc, sc) in p_chunks.iter().zip(s_chunks.iter()) {
        acc0.add(pc[0] * r_curr[sc[0]]);
        acc1.add(pc[1] * r_curr[sc[1]]);
        acc2.add(pc[2] * r_curr[sc[2]]);
        acc3.add(pc[3] * r_curr[sc[3]]);
    }
    for (&p, &src) in p_rem.iter().zip(s_rem.iter()) {
        acc0.add(p * r_curr[src]);
    }
    acc0.merge(acc1);
    acc2.merge(acc3);
    acc0.merge(acc2);
    acc0.total()
}

#[inline]
fn sum_slice_4x(slice: &[f64]) -> NeumaierSum {
    let mut acc0 = NeumaierSum::new();
    let mut acc1 = NeumaierSum::new();
    let mut acc2 = NeumaierSum::new();
    let mut acc3 = NeumaierSum::new();

    let (chunks, rem) = slice.as_chunks::<4>();
    for c in chunks {
        acc0.add(c[0]);
        acc1.add(c[1]);
        acc2.add(c[2]);
        acc3.add(c[3]);
    }
    for &v in rem {
        acc0.add(v);
    }
    acc0.merge(acc1);
    acc2.merge(acc3);
    acc0.merge(acc2);
    acc0
}

#[inline]
fn scale_and_residual_slice_4x(r_next: &mut [f64], r_curr: &[f64], scale: f64) -> NeumaierSum {
    let mut acc0 = NeumaierSum::new();
    let mut acc1 = NeumaierSum::new();
    let mut acc2 = NeumaierSum::new();
    let mut acc3 = NeumaierSum::new();

    let (n_chunks, n_rem) = r_next.as_chunks_mut::<4>();
    let (c_chunks, c_rem) = r_curr.as_chunks::<4>();
    for (nc, cc) in n_chunks.iter_mut().zip(c_chunks.iter()) {
        let v0 = nc[0] * scale;
        let v1 = nc[1] * scale;
        let v2 = nc[2] * scale;
        let v3 = nc[3] * scale;
        nc[0] = v0;
        nc[1] = v1;
        nc[2] = v2;
        nc[3] = v3;
        acc0.add((v0 - cc[0]).abs());
        acc1.add((v1 - cc[1]).abs());
        acc2.add((v2 - cc[2]).abs());
        acc3.add((v3 - cc[3]).abs());
    }
    for (nv, &cv) in n_rem.iter_mut().zip(c_rem.iter()) {
        let v = *nv * scale;
        *nv = v;
        acc0.add((v - cv).abs());
    }
    acc0.merge(acc1);
    acc2.merge(acc3);
    acc0.merge(acc2);
    acc0
}

fn compute_block_sums(r_next: &[f64], num_threads: usize, block_sums: &mut [NeumaierSum]) {
    let num_blocks = block_sums.len();
    if num_threads <= 1 || num_blocks <= 2 {
        for (chunk, out) in r_next.chunks(NORM_BLOCK_SIZE).zip(block_sums.iter_mut()) {
            *out = sum_slice_4x(chunk);
        }
    } else {
        let blocks_per_thread = num_blocks.div_ceil(num_threads);
        let elems_per_thread = blocks_per_thread * NORM_BLOCK_SIZE;
        thread::scope(|scope| {
            for (data_part, sums_part) in r_next
                .chunks(elems_per_thread)
                .zip(block_sums.chunks_mut(blocks_per_thread))
            {
                scope.spawn(move || {
                    for (chunk, out) in data_part.chunks(NORM_BLOCK_SIZE).zip(sums_part.iter_mut())
                    {
                        *out = sum_slice_4x(chunk);
                    }
                });
            }
        });
    }
}

fn scale_and_residual_blocks(
    r_next: &mut [f64],
    r_curr: &[f64],
    scale: f64,
    num_threads: usize,
    block_res: &mut [NeumaierSum],
) {
    let num_blocks = block_res.len();
    if num_threads <= 1 || num_blocks <= 2 {
        for ((n_chunk, c_chunk), out) in r_next
            .chunks_mut(NORM_BLOCK_SIZE)
            .zip(r_curr.chunks(NORM_BLOCK_SIZE))
            .zip(block_res.iter_mut())
        {
            *out = scale_and_residual_slice_4x(n_chunk, c_chunk, scale);
        }
    } else {
        let blocks_per_thread = num_blocks.div_ceil(num_threads);
        let elems_per_thread = blocks_per_thread * NORM_BLOCK_SIZE;
        thread::scope(|scope| {
            for ((next_part, curr_part), res_part) in r_next
                .chunks_mut(elems_per_thread)
                .zip(r_curr.chunks(elems_per_thread))
                .zip(block_res.chunks_mut(blocks_per_thread))
            {
                scope.spawn(move || {
                    for ((n_chunk, c_chunk), out) in next_part
                        .chunks_mut(NORM_BLOCK_SIZE)
                        .zip(curr_part.chunks(NORM_BLOCK_SIZE))
                        .zip(res_part.iter_mut())
                    {
                        *out = scale_and_residual_slice_4x(n_chunk, c_chunk, scale);
                    }
                });
            }
        });
    }
}

#[inline]
fn sum_indexed_4x(values: &[f64], indices: &[usize]) -> f64 {
    let mut acc0 = NeumaierSum::new();
    let mut acc1 = NeumaierSum::new();
    let mut acc2 = NeumaierSum::new();
    let mut acc3 = NeumaierSum::new();

    let (chunks, rem) = indices.as_chunks::<4>();
    for c in chunks {
        acc0.add(values[c[0]]);
        acc1.add(values[c[1]]);
        acc2.add(values[c[2]]);
        acc3.add(values[c[3]]);
    }
    for &idx in rem {
        acc0.add(values[idx]);
    }
    acc0.merge(acc1);
    acc2.merge(acc3);
    acc0.merge(acc2);
    acc0.total()
}
