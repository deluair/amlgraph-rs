//! Sparse power-iteration PageRank and Personalized PageRank (PPR) risk propagation.
//!
//! Reference: `docs/MATH_SPEC.md`, Section 4; Page et al. (1999); Haveliwala (2002).

use std::cmp::Ordering;
use std::hint;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::thread;

use crate::error::{AmlgraphError, Result};
use crate::graph::TransactionGraph;
use crate::linalg::NeumaierSum;

/// Fixed block granularity for thread-invariant parallel vector normalization and $L_1$ residuals.
const NORM_BLOCK_SIZE: usize = 4096;
/// Maximum CSC column length that uses 4-way unrolled FMA accumulation (non-negative terms).
/// Worst-case rounding error for `<= 64` non-negative terms in `[0, 1]` is `< 1e-14`.
const FMA_DOT_MAX_DEG: usize = 64;
/// Spin iterations before yielding in the sense-reversing persistent worker barrier.
const BARRIER_SPIN_LIMIT: u32 = 4096;
/// Dangling-node threshold below which every worker sums dangling mass locally, skipping Barrier 4.
const DANGLING_LOCAL_LIMIT: usize = 256;

/// Lock-free, safe-Rust sense-reversing barrier for persistent `std::thread::scope` workers.
struct SpinBarrier {
    remaining: AtomicUsize,
    sense: AtomicUsize,
    parties: usize,
}

impl SpinBarrier {
    #[inline]
    fn new(parties: usize) -> Self {
        Self {
            remaining: AtomicUsize::new(parties),
            sense: AtomicUsize::new(0),
            parties,
        }
    }

    #[inline]
    fn wait(&self, local_sense: &mut usize) {
        let target = *local_sense ^ 1;
        *local_sense = target;
        if self.remaining.fetch_sub(1, AtomicOrdering::AcqRel) == 1 {
            // All parties have arrived; reset counter before releasing waiters.
            self.remaining.store(self.parties, AtomicOrdering::Relaxed);
            self.sense.store(target, AtomicOrdering::Release);
        } else {
            let mut spins = 0_u32;
            while self.sense.load(AtomicOrdering::Acquire) != target {
                if spins < BARRIER_SPIN_LIMIT {
                    hint::spin_loop();
                    spins += 1;
                } else {
                    thread::yield_now();
                }
            }
        }
    }
}

#[inline]
fn atomic_load_f64(slot: &AtomicU64) -> f64 {
    f64::from_bits(slot.load(AtomicOrdering::Relaxed))
}

#[inline]
fn atomic_store_f64(slot: &AtomicU64, val: f64) {
    slot.store(val.to_bits(), AtomicOrdering::Relaxed);
}

#[inline]
fn store_neumaier_pair(pair: &[AtomicU64; 2], acc: NeumaierSum) {
    let (sum, comp) = acc.parts();
    atomic_store_f64(&pair[0], sum);
    atomic_store_f64(&pair[1], comp);
}

#[inline]
fn load_merge_neumaier_pairs(pairs: &[[AtomicU64; 2]]) -> f64 {
    let mut total = NeumaierSum::new();
    for pair in pairs {
        total.merge(NeumaierSum::from_parts(
            atomic_load_f64(&pair[0]),
            atomic_load_f64(&pair[1]),
        ));
    }
    total.total()
}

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
    col_sources: Vec<u32>,
    col_probs: Vec<f64>,
    dangling_nodes: Vec<usize>,
}

struct CollapsedChunk {
    trip_u: Vec<u32>,
    trip_v: Vec<u32>,
    trip_p: Vec<f64>,
    in_deg_local: Vec<u32>,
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
    let num_vertices = out_offsets.len().saturating_sub(1);
    let est_edges = out_offsets[u_end] - out_offsets[u_start];
    let mut trip_u: Vec<u32> = Vec::with_capacity(est_edges);
    let mut trip_v: Vec<u32> = Vec::with_capacity(est_edges);
    let mut trip_p: Vec<f64> = Vec::with_capacity(est_edges);
    let mut in_deg_local = vec![0_u32; num_vertices];
    let mut dangling_nodes = Vec::new();
    let mut row_buf: Vec<(usize, f64)> = Vec::new();

    for u in u_start..u_end {
        let start = out_offsets[u];
        let end = out_offsets[u + 1];
        let deg = end - start;
        if deg == 0 {
            dangling_nodes.push(u);
            continue;
        }
        let u32_id = u as u32;

        // Fast path for degree-1 vertices (common in sparse retail/vendor graphs).
        if deg == 1 {
            let dst = out_targets[start];
            let w = match weight_mode {
                EdgeWeightMode::AmountWeighted => all_amounts[out_edge_ids[start]],
                EdgeWeightMode::UnweightedMultigraph | EdgeWeightMode::UnweightedSimple => 1.0,
            };
            if w > 0.0 {
                trip_u.push(u32_id);
                trip_v.push(dst as u32);
                trip_p.push(1.0);
                in_deg_local[dst] += 1;
            } else {
                dangling_nodes.push(u);
            }
            continue;
        }

        // Fast path for degree-2 vertices (skips sort_unstable_by_key overhead).
        if deg == 2 {
            let mut d0 = out_targets[start];
            let mut d1 = out_targets[start + 1];
            let mut w0 = match weight_mode {
                EdgeWeightMode::AmountWeighted => all_amounts[out_edge_ids[start]],
                EdgeWeightMode::UnweightedMultigraph | EdgeWeightMode::UnweightedSimple => 1.0,
            };
            let mut w1 = match weight_mode {
                EdgeWeightMode::AmountWeighted => all_amounts[out_edge_ids[start + 1]],
                EdgeWeightMode::UnweightedMultigraph | EdgeWeightMode::UnweightedSimple => 1.0,
            };
            if d0 == d1 {
                let sum = match weight_mode {
                    EdgeWeightMode::AmountWeighted => {
                        let mx = w0.max(w1);
                        if mx > 1.0e290 || (mx > 0.0 && mx < 1.0e-290) {
                            (w0 / mx) + (w1 / mx)
                        } else {
                            w0 + w1
                        }
                    }
                    EdgeWeightMode::UnweightedMultigraph => 2.0,
                    EdgeWeightMode::UnweightedSimple => 1.0,
                };
                if sum > 0.0 && sum.is_finite() {
                    trip_u.push(u32_id);
                    trip_v.push(d0 as u32);
                    trip_p.push(1.0);
                    in_deg_local[d0] += 1;
                } else {
                    dangling_nodes.push(u);
                }
                continue;
            }
            if d0 > d1 {
                std::mem::swap(&mut d0, &mut d1);
                std::mem::swap(&mut w0, &mut w1);
            }
            let mx = w0.max(w1);
            let (sw0, sw1) = if mx > 1.0e290 || (mx > 0.0 && mx < 1.0e-290) {
                (w0 / mx, w1 / mx)
            } else {
                (w0, w1)
            };
            let row_sum = sw0 + sw1;
            if row_sum > 0.0 && row_sum.is_finite() {
                if sw0 > 0.0 {
                    trip_u.push(u32_id);
                    trip_v.push(d0 as u32);
                    trip_p.push(sw0 / row_sum);
                    in_deg_local[d0] += 1;
                }
                if sw1 > 0.0 {
                    trip_u.push(u32_id);
                    trip_v.push(d1 as u32);
                    trip_p.push(sw1 / row_sum);
                    in_deg_local[d1] += 1;
                }
            } else {
                dangling_nodes.push(u);
            }
            continue;
        }

        let out_eids = &out_edge_ids[start..end];
        let out_dsts = &out_targets[start..end];

        row_buf.clear();
        let mut max_edge_w = 0.0_f64;
        let mut sorted = true;
        let mut prev_dst = 0_usize;
        for (idx, (&eid, &dst)) in out_eids.iter().zip(out_dsts.iter()).enumerate() {
            let w = match weight_mode {
                EdgeWeightMode::AmountWeighted => all_amounts[eid],
                EdgeWeightMode::UnweightedMultigraph | EdgeWeightMode::UnweightedSimple => 1.0,
            };
            if w > max_edge_w {
                max_edge_w = w;
            }
            if idx > 0 && dst < prev_dst {
                sorted = false;
            }
            prev_dst = dst;
            row_buf.push((dst, w));
        }
        if !sorted {
            row_buf.sort_unstable_by_key(|&(dst, _)| dst);
        }

        // In-place compaction inside `row_buf` avoids allocating or touching a second `merged` buffer.
        let scale_row = max_edge_w > 1.0e290 || (max_edge_w > 0.0 && max_edge_w < 1.0e-290);
        let mut row_sum_acc = NeumaierSum::new();
        let mut write_idx = 0_usize;
        let mut i = 0_usize;
        let len = row_buf.len();
        while i < len {
            let dst = row_buf[i].0;
            let mut pair_acc = NeumaierSum::new();
            let mut count = 0_usize;
            while i < len && row_buf[i].0 == dst {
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
                row_buf[write_idx] = (dst, pair_weight);
                write_idx += 1;
            }
        }

        let row_sum = row_sum_acc.total();
        if row_sum <= 0.0 || !row_sum.is_finite() {
            dangling_nodes.push(u);
            continue;
        }
        let inv_row_sum = 1.0 / row_sum;
        for &(dst, w) in &row_buf[..write_idx] {
            trip_u.push(u32_id);
            trip_v.push(dst as u32);
            trip_p.push(w * inv_row_sum);
            in_deg_local[dst] += 1;
        }
    }

    CollapsedChunk {
        trip_u,
        trip_v,
        trip_p,
        in_deg_local,
        dangling_nodes,
    }
}

fn build_collapsed_csc(
    graph: &TransactionGraph,
    weight_mode: EdgeWeightMode,
    requested_threads: usize,
) -> Result<CollapsedCscTransition> {
    let n = graph.num_vertices();
    if n > (u32::MAX as usize) {
        return Err(AmlgraphError::invalid_param(
            "num_vertices",
            "compact u32 CSC index limit exceeded",
        ));
    }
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

    let mut in_deg = vec![0_usize; n];
    let mut nnz = 0_usize;
    let mut dangling_cap = 0_usize;
    for chunk in &chunks {
        nnz += chunk.trip_v.len();
        dangling_cap += chunk.dangling_nodes.len();
        for (dst_deg, &loc) in in_deg.iter_mut().zip(chunk.in_deg_local.iter()) {
            *dst_deg += loc as usize;
        }
    }

    let mut col_offsets = Vec::with_capacity(n + 1);
    col_offsets.push(0);
    for deg in in_deg {
        col_offsets.push(col_offsets[col_offsets.len() - 1] + deg);
    }

    let mut col_sources = vec![0_u32; nnz];
    let mut col_probs = vec![0.0_f64; nnz];
    let mut cursor = col_offsets[..n].to_vec();
    let mut dangling_nodes = Vec::with_capacity(dangling_cap);

    // Chunks are ordered ascending by `u`, and within each chunk triplets are ascending by `u`,
    // guaranteeing each CSC column is sorted ascending by `u` for bit-identical pull-SpMV sums.
    for chunk in chunks {
        dangling_nodes.extend(chunk.dangling_nodes);
        for ((&u, &v), &p) in chunk
            .trip_u
            .iter()
            .zip(chunk.trip_v.iter())
            .zip(chunk.trip_p.iter())
        {
            let vi = v as usize;
            let pos = cursor[vi];
            col_sources[pos] = u;
            col_probs[pos] = p;
            cursor[vi] = pos + 1;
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

    if spmv_ranges.len() <= 1 {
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
            for (chunk, out) in r_next.chunks(NORM_BLOCK_SIZE).zip(block_sums.iter_mut()) {
                *out = sum_slice_4x(chunk);
            }
            let mut sum_acc = NeumaierSum::new();
            for &bs in &block_sums {
                sum_acc.merge(bs);
            }
            let sum_r = sum_acc.total();
            let scale = if sum_r > 0.0 { 1.0 / sum_r } else { 1.0 };

            for ((n_chunk, c_chunk), out) in r_next
                .chunks_mut(NORM_BLOCK_SIZE)
                .zip(r_curr.chunks(NORM_BLOCK_SIZE))
                .zip(block_sums.iter_mut())
            {
                *out = scale_and_residual_slice_4x(n_chunk, c_chunk, scale);
            }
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

        return Ok(PageRankResult {
            scores: r_curr,
            iterations,
            residual_l1,
            error_bound_l1: contraction_factor * residual_l1,
            converged,
            dangling_mass,
        });
    }

    // Persistent safe-Rust worker pool: spawns OS threads ONCE per solve instead of 3x per iteration!
    let workers = spmv_ranges.len();
    let num_norm_blocks = n.div_ceil(NORM_BLOCK_SIZE);
    let blocks_per_worker = num_norm_blocks.div_ceil(workers);

    let buf_a: Vec<AtomicU64> = match v_dist {
        TeleportDist::Uniform(inv_n) => (0..n).map(|_| AtomicU64::new(inv_n.to_bits())).collect(),
        TeleportDist::Custom(v_vec) => v_vec.iter().map(|&v| AtomicU64::new(v.to_bits())).collect(),
    };
    let buf_b: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
    let block_sums: [Vec<[AtomicU64; 2]>; 2] = [
        (0..num_norm_blocks)
            .map(|_| [AtomicU64::new(0), AtomicU64::new(0)])
            .collect(),
        (0..num_norm_blocks)
            .map(|_| [AtomicU64::new(0), AtomicU64::new(0)])
            .collect(),
    ];
    let block_res: [Vec<[AtomicU64; 2]>; 2] = [
        (0..num_norm_blocks)
            .map(|_| [AtomicU64::new(0), AtomicU64::new(0)])
            .collect(),
        (0..num_norm_blocks)
            .map(|_| [AtomicU64::new(0), AtomicU64::new(0)])
            .collect(),
    ];
    let local_dangling = csc.dangling_nodes.len() <= DANGLING_LOCAL_LIMIT;
    let dangling_buf: [AtomicU64; 2] = [
        AtomicU64::new(sum_indexed_atomic_4x(&buf_a, &csc.dangling_nodes).to_bits()),
        AtomicU64::new(0),
    ];
    let barrier = SpinBarrier::new(workers);
    let max_iterations = config.max_iterations;
    let tolerance = config.tolerance;

    let buf_a_ref = &buf_a;
    let buf_b_ref = &buf_b;
    let block_sums_ref = &block_sums;
    let block_res_ref = &block_res;
    let dangling_buf_ref = &dangling_buf;
    let barrier_ref = &barrier;
    let ranges_ref = &spmv_ranges;

    let (iterations, residual_l1, converged, dangling_mass) = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (tid, &(spmv_start, spmv_end)) in ranges_ref.iter().enumerate() {
            handles.push(scope.spawn(move || {
                let norm_b_start = (tid * blocks_per_worker).min(num_norm_blocks);
                let norm_b_end = (norm_b_start + blocks_per_worker).min(num_norm_blocks);
                let mut sense = 0_usize;
                let mut last_iter = 0_usize;
                let mut last_res = f64::INFINITY;
                let mut did_converge = false;
                let mut dang_in = atomic_load_f64(&dangling_buf_ref[0]);

                for iter in 1..=max_iterations {
                    last_iter = iter;
                    let parity = (iter - 1) & 1;
                    let (src, dst) = if parity == 0 {
                        (buf_a_ref, buf_b_ref)
                    } else {
                        (buf_b_ref, buf_a_ref)
                    };
                    if !local_dangling {
                        dang_in = atomic_load_f64(&dangling_buf_ref[parity]);
                    }
                    let alpha_dangling = alpha * dang_in;

                    // Phase 1: Work-balanced pull SpMV into `dst`.
                    pull_spmv_chunk_atomic(
                        spmv_start,
                        spmv_end,
                        src,
                        dst,
                        csc,
                        v_dist,
                        d_dist,
                        alpha,
                        alpha_dangling,
                        one_minus_alpha,
                    );
                    barrier_ref.wait(&mut sense);

                    // Phase 2: Fixed-block Neumaier L1 sum over `dst` (thread-invariant order).
                    for (b, slot) in block_sums_ref[parity]
                        .iter()
                        .enumerate()
                        .take(norm_b_end)
                        .skip(norm_b_start)
                    {
                        let lo = b * NORM_BLOCK_SIZE;
                        let hi = (lo + NORM_BLOCK_SIZE).min(n);
                        let acc = sum_atomic_slice_4x(&dst[lo..hi]);
                        store_neumaier_pair(slot, acc);
                    }
                    barrier_ref.wait(&mut sense);

                    // Every worker merges the tiny block-sum table identically (avoids an extra broadcast barrier).
                    let sum_r = load_merge_neumaier_pairs(&block_sums_ref[parity]);
                    let scale = if sum_r > 0.0 { 1.0 / sum_r } else { 1.0 };

                    // Phase 3: Fused scaling + L1 residual.
                    for (b, slot) in block_res_ref[parity]
                        .iter()
                        .enumerate()
                        .take(norm_b_end)
                        .skip(norm_b_start)
                    {
                        let lo = b * NORM_BLOCK_SIZE;
                        let hi = (lo + NORM_BLOCK_SIZE).min(n);
                        let acc =
                            scale_and_residual_atomic_slice_4x(&dst[lo..hi], &src[lo..hi], scale);
                        store_neumaier_pair(slot, acc);
                    }
                    barrier_ref.wait(&mut sense);

                    let res_l1 = load_merge_neumaier_pairs(&block_res_ref[parity]);
                    last_res = res_l1;
                    if local_dangling {
                        // Every worker reads the small dangling slice directly after Barrier 3 (saves Barrier 4).
                        dang_in = sum_indexed_atomic_4x(dst, &csc.dangling_nodes);
                        if res_l1 <= tolerance {
                            did_converge = true;
                            break;
                        }
                    } else {
                        if tid == 0 {
                            let d_new = sum_indexed_atomic_4x(dst, &csc.dangling_nodes);
                            atomic_store_f64(&dangling_buf_ref[parity ^ 1], d_new);
                            dang_in = d_new;
                        }
                        if res_l1 <= tolerance {
                            did_converge = true;
                            break;
                        }
                        // Ensure thread 0 published `dangling_buf[parity ^ 1]` before next iter Phase 1.
                        barrier_ref.wait(&mut sense);
                    }
                }
                (last_iter, last_res, did_converge, dang_in)
            }));
        }
        let mut out = (0_usize, f64::INFINITY, false, 0.0_f64);
        for (i, h) in handles.into_iter().enumerate() {
            let res = h.join().unwrap_or((0, f64::INFINITY, false, 0.0));
            if i == 0 {
                out = res;
            }
        }
        out
    });

    // After iteration `iterations`, `dst` was written to `buf_b` when `iterations` is odd, `buf_a` when even.
    let final_buf = if (iterations & 1) == 1 {
        &buf_b
    } else {
        &buf_a
    };
    let scores: Vec<f64> = final_buf.iter().map(atomic_load_f64).collect();

    Ok(PageRankResult {
        scores,
        iterations,
        residual_l1,
        error_bound_l1: contraction_factor * residual_l1,
        converged,
        dangling_mass,
    })
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn pull_spmv_chunk_atomic(
    start_vertex: usize,
    end_vertex: usize,
    r_curr: &[AtomicU64],
    r_next: &[AtomicU64],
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
            for j in start_vertex..end_vertex {
                let s = csc.col_offsets[j];
                let e = csc.col_offsets[j + 1];
                let col_sum =
                    spmv_col_dot_atomic_4x(&csc.col_probs[s..e], &csc.col_sources[s..e], r_curr);
                atomic_store_f64(&r_next[j], alpha * col_sum + base_add);
            }
        }
        (TeleportDist::Uniform(d_unif), TeleportDist::Custom(v_vec)) => {
            let dang_add = alpha_dangling * d_unif;
            for j in start_vertex..end_vertex {
                let s = csc.col_offsets[j];
                let e = csc.col_offsets[j + 1];
                let col_sum =
                    spmv_col_dot_atomic_4x(&csc.col_probs[s..e], &csc.col_sources[s..e], r_curr);
                atomic_store_f64(
                    &r_next[j],
                    alpha * col_sum + dang_add + one_minus_alpha * v_vec[j],
                );
            }
        }
        (TeleportDist::Custom(d_vec), TeleportDist::Custom(v_vec)) => {
            for j in start_vertex..end_vertex {
                let s = csc.col_offsets[j];
                let e = csc.col_offsets[j + 1];
                let col_sum =
                    spmv_col_dot_atomic_4x(&csc.col_probs[s..e], &csc.col_sources[s..e], r_curr);
                atomic_store_f64(
                    &r_next[j],
                    alpha * col_sum + alpha_dangling * d_vec[j] + one_minus_alpha * v_vec[j],
                );
            }
        }
        (TeleportDist::Custom(d_vec), TeleportDist::Uniform(v_unif)) => {
            let tele_add = one_minus_alpha * v_unif;
            for j in start_vertex..end_vertex {
                let s = csc.col_offsets[j];
                let e = csc.col_offsets[j + 1];
                let col_sum =
                    spmv_col_dot_atomic_4x(&csc.col_probs[s..e], &csc.col_sources[s..e], r_curr);
                atomic_store_f64(
                    &r_next[j],
                    alpha * col_sum + alpha_dangling * d_vec[j] + tele_add,
                );
            }
        }
    }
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
                let s = csc.col_offsets[j];
                let e = csc.col_offsets[j + 1];
                let col_sum = spmv_col_dot_4x(&csc.col_probs[s..e], &csc.col_sources[s..e], r_curr);
                *slot = alpha * col_sum + base_add;
            }
        }
        (TeleportDist::Uniform(d_unif), TeleportDist::Custom(v_vec)) => {
            let dang_add = alpha_dangling * d_unif;
            for (offset, slot) in out_chunk.iter_mut().enumerate() {
                let j = start_vertex + offset;
                let s = csc.col_offsets[j];
                let e = csc.col_offsets[j + 1];
                let col_sum = spmv_col_dot_4x(&csc.col_probs[s..e], &csc.col_sources[s..e], r_curr);
                *slot = alpha * col_sum + dang_add + one_minus_alpha * v_vec[j];
            }
        }
        (TeleportDist::Custom(d_vec), TeleportDist::Custom(v_vec)) => {
            for (offset, slot) in out_chunk.iter_mut().enumerate() {
                let j = start_vertex + offset;
                let s = csc.col_offsets[j];
                let e = csc.col_offsets[j + 1];
                let col_sum = spmv_col_dot_4x(&csc.col_probs[s..e], &csc.col_sources[s..e], r_curr);
                *slot = alpha * col_sum + alpha_dangling * d_vec[j] + one_minus_alpha * v_vec[j];
            }
        }
        (TeleportDist::Custom(d_vec), TeleportDist::Uniform(v_unif)) => {
            let tele_add = one_minus_alpha * v_unif;
            for (offset, slot) in out_chunk.iter_mut().enumerate() {
                let j = start_vertex + offset;
                let s = csc.col_offsets[j];
                let e = csc.col_offsets[j + 1];
                let col_sum = spmv_col_dot_4x(&csc.col_probs[s..e], &csc.col_sources[s..e], r_curr);
                *slot = alpha * col_sum + alpha_dangling * d_vec[j] + tele_add;
            }
        }
    }
}

#[inline]
fn spmv_col_dot_4x(probs: &[f64], sources: &[u32], r_curr: &[f64]) -> f64 {
    let len = probs.len();
    if len == 0 {
        return 0.0;
    }
    if len == 1 {
        return probs[0] * r_curr[sources[0] as usize];
    }
    if len <= FMA_DOT_MAX_DEG {
        // Plain IEEE-754 mul+add avoids baseline x86_64 libm `fma` IFUNC calls while remaining
        // auto-contracted to hardware FMA when compiled with `+fma` / `target-cpu=native`.
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let (p_chunks, p_rem) = probs.as_chunks::<4>();
        let (s_chunks, s_rem) = sources.as_chunks::<4>();
        for (pc, sc) in p_chunks.iter().zip(s_chunks.iter()) {
            s0 += pc[0] * r_curr[sc[0] as usize];
            s1 += pc[1] * r_curr[sc[1] as usize];
            s2 += pc[2] * r_curr[sc[2] as usize];
            s3 += pc[3] * r_curr[sc[3] as usize];
        }
        for (&p, &src) in p_rem.iter().zip(s_rem.iter()) {
            s0 += p * r_curr[src as usize];
        }
        return (s0 + s1) + (s2 + s3);
    }

    let mut acc0 = NeumaierSum::new();
    let mut acc1 = NeumaierSum::new();
    let mut acc2 = NeumaierSum::new();
    let mut acc3 = NeumaierSum::new();

    let (p_chunks, p_rem) = probs.as_chunks::<4>();
    let (s_chunks, s_rem) = sources.as_chunks::<4>();

    for (pc, sc) in p_chunks.iter().zip(s_chunks.iter()) {
        acc0.add(pc[0] * r_curr[sc[0] as usize]);
        acc1.add(pc[1] * r_curr[sc[1] as usize]);
        acc2.add(pc[2] * r_curr[sc[2] as usize]);
        acc3.add(pc[3] * r_curr[sc[3] as usize]);
    }
    for (&p, &src) in p_rem.iter().zip(s_rem.iter()) {
        acc0.add(p * r_curr[src as usize]);
    }
    acc0.merge(acc1);
    acc2.merge(acc3);
    acc0.merge(acc2);
    acc0.total()
}

#[inline]
fn spmv_col_dot_atomic_4x(probs: &[f64], sources: &[u32], r_curr: &[AtomicU64]) -> f64 {
    let len = probs.len();
    if len == 0 {
        return 0.0;
    }
    if len == 1 {
        return probs[0] * atomic_load_f64(&r_curr[sources[0] as usize]);
    }
    if len <= FMA_DOT_MAX_DEG {
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let (p_chunks, p_rem) = probs.as_chunks::<4>();
        let (s_chunks, s_rem) = sources.as_chunks::<4>();
        for (pc, sc) in p_chunks.iter().zip(s_chunks.iter()) {
            s0 += pc[0] * atomic_load_f64(&r_curr[sc[0] as usize]);
            s1 += pc[1] * atomic_load_f64(&r_curr[sc[1] as usize]);
            s2 += pc[2] * atomic_load_f64(&r_curr[sc[2] as usize]);
            s3 += pc[3] * atomic_load_f64(&r_curr[sc[3] as usize]);
        }
        for (&p, &src) in p_rem.iter().zip(s_rem.iter()) {
            s0 += p * atomic_load_f64(&r_curr[src as usize]);
        }
        return (s0 + s1) + (s2 + s3);
    }

    let mut acc0 = NeumaierSum::new();
    let mut acc1 = NeumaierSum::new();
    let mut acc2 = NeumaierSum::new();
    let mut acc3 = NeumaierSum::new();

    let (p_chunks, p_rem) = probs.as_chunks::<4>();
    let (s_chunks, s_rem) = sources.as_chunks::<4>();

    for (pc, sc) in p_chunks.iter().zip(s_chunks.iter()) {
        acc0.add(pc[0] * atomic_load_f64(&r_curr[sc[0] as usize]));
        acc1.add(pc[1] * atomic_load_f64(&r_curr[sc[1] as usize]));
        acc2.add(pc[2] * atomic_load_f64(&r_curr[sc[2] as usize]));
        acc3.add(pc[3] * atomic_load_f64(&r_curr[sc[3] as usize]));
    }
    for (&p, &src) in p_rem.iter().zip(s_rem.iter()) {
        acc0.add(p * atomic_load_f64(&r_curr[src as usize]));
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
fn sum_atomic_slice_4x(slice: &[AtomicU64]) -> NeumaierSum {
    let mut acc0 = NeumaierSum::new();
    let mut acc1 = NeumaierSum::new();
    let mut acc2 = NeumaierSum::new();
    let mut acc3 = NeumaierSum::new();

    let (chunks, rem) = slice.as_chunks::<4>();
    for c in chunks {
        acc0.add(atomic_load_f64(&c[0]));
        acc1.add(atomic_load_f64(&c[1]));
        acc2.add(atomic_load_f64(&c[2]));
        acc3.add(atomic_load_f64(&c[3]));
    }
    for v in rem {
        acc0.add(atomic_load_f64(v));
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

#[inline]
fn scale_and_residual_atomic_slice_4x(
    r_next: &[AtomicU64],
    r_curr: &[AtomicU64],
    scale: f64,
) -> NeumaierSum {
    let mut acc0 = NeumaierSum::new();
    let mut acc1 = NeumaierSum::new();
    let mut acc2 = NeumaierSum::new();
    let mut acc3 = NeumaierSum::new();

    let (n_chunks, n_rem) = r_next.as_chunks::<4>();
    let (c_chunks, c_rem) = r_curr.as_chunks::<4>();
    for (nc, cc) in n_chunks.iter().zip(c_chunks.iter()) {
        let v0 = atomic_load_f64(&nc[0]) * scale;
        let v1 = atomic_load_f64(&nc[1]) * scale;
        let v2 = atomic_load_f64(&nc[2]) * scale;
        let v3 = atomic_load_f64(&nc[3]) * scale;
        atomic_store_f64(&nc[0], v0);
        atomic_store_f64(&nc[1], v1);
        atomic_store_f64(&nc[2], v2);
        atomic_store_f64(&nc[3], v3);
        acc0.add((v0 - atomic_load_f64(&cc[0])).abs());
        acc1.add((v1 - atomic_load_f64(&cc[1])).abs());
        acc2.add((v2 - atomic_load_f64(&cc[2])).abs());
        acc3.add((v3 - atomic_load_f64(&cc[3])).abs());
    }
    for (nv, cv) in n_rem.iter().zip(c_rem.iter()) {
        let v = atomic_load_f64(nv) * scale;
        atomic_store_f64(nv, v);
        acc0.add((v - atomic_load_f64(cv)).abs());
    }
    acc0.merge(acc1);
    acc2.merge(acc3);
    acc0.merge(acc2);
    acc0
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

#[inline]
fn sum_indexed_atomic_4x(values: &[AtomicU64], indices: &[usize]) -> f64 {
    let mut acc0 = NeumaierSum::new();
    let mut acc1 = NeumaierSum::new();
    let mut acc2 = NeumaierSum::new();
    let mut acc3 = NeumaierSum::new();

    let (chunks, rem) = indices.as_chunks::<4>();
    for c in chunks {
        acc0.add(atomic_load_f64(&values[c[0]]));
        acc1.add(atomic_load_f64(&values[c[1]]));
        acc2.add(atomic_load_f64(&values[c[2]]));
        acc3.add(atomic_load_f64(&values[c[3]]));
    }
    for &idx in rem {
        acc0.add(atomic_load_f64(&values[idx]));
    }
    acc0.merge(acc1);
    acc2.merge(acc3);
    acc0.merge(acc2);
    acc0.total()
}
