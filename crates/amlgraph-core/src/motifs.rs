//! Exact bounded-length elementary directed cycle and temporal layering chain motif detection.
//!
//! Reference: `docs/MATH_SPEC.md`, Section 3; Johnson (1975).

use std::thread;

use crate::error::{AmlgraphError, Result};
use crate::graph::TransactionGraph;
use crate::linalg::NeumaierSum;

/// Counting semantics for bounded-length directed cycle enumeration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CycleMode {
    /// Static simple-graph elementary cycles deduplicated over collapsed directed arcs,
    /// canonicalized by minimum vertex ID (exact parity with `networkx.simple_cycles`).
    TopologicalSimple,
    /// Causal multigraph round-trip cycles requiring non-decreasing timestamps, bounded total
    /// duration, and hop-by-hop amount conservation.
    TemporalFlow,
}

/// Configuration for bounded-length directed cycle enumeration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CycleConfig {
    /// Topological or temporal-flow counting semantics.
    pub mode: CycleMode,
    /// Minimum elementary cycle length $L_{\min} \ge 2$ (default `2`).
    pub min_length: usize,
    /// Maximum elementary cycle length $L_{\max} \ge L_{\min}$ (default `4`).
    pub max_length: usize,
    /// Maximum elapsed time $t_{e_{L-1}} - t_{e_0}$ for `TemporalFlow` mode (`None` = unbounded).
    pub max_window_seconds: Option<i64>,
    /// Minimum edge amount filter for `TemporalFlow` mode (default `0.0`).
    pub min_amount: f64,
    /// Minimum hop-to-hop amount retention ratio $\alpha_{\min} = w_{e_j} / w_{e_{j-1}}$ (default `0.80`).
    pub min_retention_ratio: f64,
    /// Maximum hop-to-hop amount retention ratio $\alpha_{\max} = w_{e_j} / w_{e_{j-1}}$ (default `1.05`).
    pub max_retention_ratio: f64,
    /// Optional explicit enumeration cap; when hit, `CycleReport::truncated` is set to `true`.
    pub max_cycles: Option<usize>,
}

impl Default for CycleConfig {
    fn default() -> Self {
        Self {
            mode: CycleMode::TopologicalSimple,
            min_length: 2,
            max_length: 4,
            max_window_seconds: None,
            min_amount: 0.0,
            min_retention_ratio: 0.80,
            max_retention_ratio: 1.05,
            max_cycles: None,
        }
    }
}

impl CycleConfig {
    /// Validates cycle enumeration configuration parameters.
    pub fn validate(&self) -> Result<()> {
        if self.min_length < 2 {
            return Err(AmlgraphError::invalid_param(
                "min_length",
                "elementary cycles require min_length >= 2",
            ));
        }
        if self.max_length < self.min_length {
            return Err(AmlgraphError::invalid_param(
                "max_length",
                "must be >= min_length",
            ));
        }
        if let Some(win) = self.max_window_seconds {
            if win < 0 {
                return Err(AmlgraphError::invalid_param(
                    "max_window_seconds",
                    "must be non-negative",
                ));
            }
        }
        if !self.min_amount.is_finite() || self.min_amount < 0.0 {
            return Err(AmlgraphError::invalid_param(
                "min_amount",
                "must be finite and non-negative",
            ));
        }
        if !self.min_retention_ratio.is_finite()
            || !self.max_retention_ratio.is_finite()
            || self.min_retention_ratio <= 0.0
            || self.max_retention_ratio < self.min_retention_ratio
        {
            return Err(AmlgraphError::invalid_param(
                "retention_ratio",
                "requires 0 < min_retention_ratio <= max_retention_ratio",
            ));
        }
        if matches!(self.max_cycles, Some(0)) {
            return Err(AmlgraphError::invalid_param(
                "max_cycles",
                "when specified, max_cycles must be >= 1",
            ));
        }
        Ok(())
    }
}

/// A single canonical elementary directed cycle.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectedCycle {
    /// Ordered distinct vertices `[v_0, v_1, ..., v_{L-1}]` forming the cycle.
    pub vertices: Vec<usize>,
    /// Edge IDs `[e_0, ..., e_{L-1}]` in `TemporalFlow` mode (empty in `TopologicalSimple`).
    pub edge_ids: Vec<usize>,
    /// Cycle length $L$.
    pub length: usize,
    /// Minimum edge amount along the cycle (`0.0` in `TopologicalSimple` mode).
    pub min_amount: f64,
    /// Total compensated amount along the cycle (`0.0` in `TopologicalSimple` mode).
    pub total_amount: f64,
    /// Elapsed duration $t_{e_{L-1}} - t_{e_0}$ (`0` in `TopologicalSimple` mode).
    pub duration_seconds: i64,
}

/// Exact report produced by bounded-length directed cycle detection.
#[derive(Debug, Clone, PartialEq)]
pub struct CycleReport {
    /// All enumerated canonical cycles (up to `max_cycles` if set).
    pub cycles: Vec<DetectedCycle>,
    /// Exact cycle counts grouped by cycle length `(length, count)`.
    pub count_by_length: Vec<(usize, usize)>,
    /// Total count of detected cycles.
    pub total_cycles: usize,
    /// Per-vertex cycle participation count (length $V$).
    pub per_vertex_participation: Vec<usize>,
    /// `true` iff enumeration stopped early because `max_cycles` was reached.
    pub truncated: bool,
}

/// Configuration for bounded-length temporal pass-through layering chain detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayeringConfig {
    /// Minimum hop count $k_{\min} \ge 2$ (default `3`).
    pub min_hops: usize,
    /// Maximum hop count $k_{\max} \ge k_{\min}$ (default `6`).
    pub max_hops: usize,
    /// Minimum initial transfer amount $w_{e_0}$ (default `$10,000`).
    pub min_initial_amount: f64,
    /// Maximum dwell time between consecutive hops $\Delta t_{\mathrm{hop}}$ (default `86_400`s).
    pub max_hop_delay_seconds: i64,
    /// Maximum total transit duration $\Delta t_{\mathrm{total}}$ (default `604_800`s = 7 days).
    pub max_total_duration_seconds: i64,
    /// Minimum per-hop amount retention ratio $\rho_{\min}$ (default `0.85`).
    pub min_hop_retention: f64,
    /// Maximum per-hop amount retention ratio $\rho_{\max}$ (default `1.02`).
    pub max_hop_retention: f64,
    /// Minimum cumulative end-to-end retention ratio $w_{e_{k-1}} / w_{e_0}$ (default `0.50`).
    pub min_cumulative_retention: f64,
    /// Maximum cumulative end-to-end retention ratio $w_{e_{k-1}} / w_{e_0}$ (default `1.10`).
    pub max_cumulative_retention: f64,
    /// Optional cap on total chains stored; sets `LayeringReport::truncated` when hit.
    pub max_chains: Option<usize>,
}

impl Default for LayeringConfig {
    fn default() -> Self {
        Self {
            min_hops: 3,
            max_hops: 6,
            min_initial_amount: 10_000.0,
            max_hop_delay_seconds: 86_400,
            max_total_duration_seconds: 604_800,
            min_hop_retention: 0.85,
            max_hop_retention: 1.02,
            min_cumulative_retention: 0.50,
            max_cumulative_retention: 1.10,
            max_chains: None,
        }
    }
}

impl LayeringConfig {
    /// Validates layering chain configuration parameters.
    pub fn validate(&self) -> Result<()> {
        if self.min_hops < 2 {
            return Err(AmlgraphError::invalid_param(
                "min_hops",
                "layering chains require min_hops >= 2",
            ));
        }
        if self.max_hops < self.min_hops {
            return Err(AmlgraphError::invalid_param(
                "max_hops",
                "must be >= min_hops",
            ));
        }
        if !self.min_initial_amount.is_finite() || self.min_initial_amount <= 0.0 {
            return Err(AmlgraphError::invalid_param(
                "min_initial_amount",
                "must be finite and strictly positive",
            ));
        }
        if self.max_hop_delay_seconds < 0 || self.max_total_duration_seconds < 0 {
            return Err(AmlgraphError::invalid_param(
                "duration",
                "hop delay and total duration bounds must be non-negative",
            ));
        }
        if !self.min_hop_retention.is_finite()
            || !self.max_hop_retention.is_finite()
            || self.min_hop_retention <= 0.0
            || self.max_hop_retention < self.min_hop_retention
        {
            return Err(AmlgraphError::invalid_param(
                "hop_retention",
                "requires 0 < min_hop_retention <= max_hop_retention",
            ));
        }
        if !self.min_cumulative_retention.is_finite()
            || !self.max_cumulative_retention.is_finite()
            || self.min_cumulative_retention <= 0.0
            || self.max_cumulative_retention < self.min_cumulative_retention
        {
            return Err(AmlgraphError::invalid_param(
                "cumulative_retention",
                "requires 0 < min_cumulative_retention <= max_cumulative_retention",
            ));
        }
        if matches!(self.max_chains, Some(0)) {
            return Err(AmlgraphError::invalid_param(
                "max_chains",
                "when specified, max_chains must be >= 1",
            ));
        }
        Ok(())
    }
}

/// A single detected temporal pass-through layering chain.
#[derive(Debug, Clone, PartialEq)]
pub struct LayeringChain {
    /// Pairwise distinct vertices `[v_0, v_1, ..., v_k]`.
    pub vertices: Vec<usize>,
    /// Directed edge IDs `[e_0, ..., e_{k-1}]`.
    pub edge_ids: Vec<usize>,
    /// Amount of the initial hop $w_{e_0}$.
    pub initial_amount: f64,
    /// Amount of the terminal hop $w_{e_{k-1}}$.
    pub terminal_amount: f64,
    /// Cumulative retention ratio $w_{e_{k-1}} / w_{e_0}$.
    pub cumulative_retention: f64,
    /// Initial hop timestamp $t_{e_0}$.
    pub start_timestamp: i64,
    /// Terminal hop timestamp $t_{e_{k-1}}$.
    pub end_timestamp: i64,
}

/// Complete report from bounded-length layering chain enumeration.
#[derive(Debug, Clone, PartialEq)]
pub struct LayeringReport {
    /// Enumerated layering chains.
    pub chains: Vec<LayeringChain>,
    /// Exact counts grouped by hop length `(hops, count)`.
    pub count_by_hops: Vec<(usize, usize)>,
    /// Total count of detected layering chains.
    pub total_chains: usize,
    /// Per-vertex count as chain originator $v_0$ (length $V$).
    pub origin_counts: Vec<usize>,
    /// Per-vertex count as intermediate pass-through mule $v_1 \dots v_{k-1}$ (length $V$).
    pub intermediary_counts: Vec<usize>,
    /// Per-vertex count as terminal beneficiary $v_k$ (length $V$).
    pub terminal_counts: Vec<usize>,
    /// `true` iff enumeration stopped early because `max_chains` was reached.
    pub truncated: bool,
}

/// Exact bounded-length cycle and layering motif detector.
#[derive(Debug, Clone, Copy, Default)]
pub struct MotifDetector;

impl MotifDetector {
    /// Enumerates exact canonical elementary directed cycles up to `config.max_length` using
    /// automatic hardware parallelism.
    pub fn detect_cycles(graph: &TransactionGraph, config: &CycleConfig) -> Result<CycleReport> {
        Self::detect_cycles_with_threads(graph, config, 0)
    }

    /// Enumerates exact canonical elementary directed cycles up to `config.max_length` across
    /// `num_threads` (`0` = auto) with bit-identical thread invariance.
    pub fn detect_cycles_with_threads(
        graph: &TransactionGraph,
        config: &CycleConfig,
        num_threads: usize,
    ) -> Result<CycleReport> {
        config.validate()?;
        if graph.num_vertices() == 0 {
            return Err(AmlgraphError::EmptyGraph {
                context: "MotifDetector::detect_cycles".to_string(),
            });
        }
        match config.mode {
            CycleMode::TopologicalSimple => detect_cycles_topological(graph, config, num_threads),
            CycleMode::TemporalFlow => detect_cycles_temporal(graph, config, num_threads),
        }
    }

    /// Enumerates exact temporal flow-preserving layering chains of length `[min_hops, max_hops]`
    /// using automatic hardware parallelism.
    pub fn detect_layering_chains(
        graph: &TransactionGraph,
        config: &LayeringConfig,
    ) -> Result<LayeringReport> {
        Self::detect_layering_chains_with_threads(graph, config, 0)
    }

    /// Enumerates exact temporal flow-preserving layering chains of length `[min_hops, max_hops]`
    /// across `num_threads` (`0` = auto) with bit-identical thread invariance.
    pub fn detect_layering_chains_with_threads(
        graph: &TransactionGraph,
        config: &LayeringConfig,
        num_threads: usize,
    ) -> Result<LayeringReport> {
        config.validate()?;
        let n = graph.num_vertices();
        if n == 0 {
            return Err(AmlgraphError::EmptyGraph {
                context: "MotifDetector::detect_layering_chains".to_string(),
            });
        }

        let m = graph.num_edges();
        let all_amounts = graph.all_amounts();
        let all_timestamps = graph.all_timestamps();
        let edge_src = graph.edge_src_slice();
        let edge_dst = graph.edge_dst_slice();
        let out_offsets = graph.out_offsets_slice();
        let out_edge_ids = graph.out_edge_ids_slice();
        let out_targets = graph.out_targets_slice();

        let threads = if m >= 4096 {
            resolve_motif_threads(num_threads, m / 1024)
        } else {
            1
        };

        let (chains, truncated) = if threads <= 1 {
            let mut ctx = LayeringDfsCtx {
                out_offsets,
                out_edge_ids,
                out_targets,
                config,
                all_amounts,
                all_timestamps,
                on_path: vec![false; n],
                path_vertices: Vec::with_capacity(config.max_hops + 1),
                path_edges: Vec::with_capacity(config.max_hops),
                chains: Vec::new(),
                truncated: false,
            };
            run_layering_edge_range(0, m, edge_src, edge_dst, &mut ctx);
            (ctx.chains, ctx.truncated)
        } else if let Some(cap) = config.max_chains {
            let num_blocks = (threads * 4).min(m);
            let block_size = m.div_ceil(num_blocks);
            let mut merged: Vec<LayeringChain> = Vec::new();
            let mut truncated = false;
            let mut wave_start = 0_usize;

            while wave_start < num_blocks && !truncated {
                let wave_end = (wave_start + threads).min(num_blocks);
                let remaining = cap.saturating_sub(merged.len());
                let wave_cfg = LayeringConfig {
                    max_chains: Some(remaining),
                    ..*config
                };
                let wave_results =
                    thread::scope(|scope| -> Result<Vec<(Vec<LayeringChain>, bool)>> {
                        let mut handles = Vec::with_capacity(wave_end - wave_start);
                        for b in wave_start..wave_end {
                            let e_start = b * block_size;
                            let e_end = (e_start + block_size).min(m);
                            handles.push(scope.spawn(move || {
                                let mut ctx = LayeringDfsCtx {
                                    out_offsets,
                                    out_edge_ids,
                                    out_targets,
                                    config: &wave_cfg,
                                    all_amounts,
                                    all_timestamps,
                                    on_path: vec![false; n],
                                    path_vertices: Vec::with_capacity(wave_cfg.max_hops + 1),
                                    path_edges: Vec::with_capacity(wave_cfg.max_hops),
                                    chains: Vec::new(),
                                    truncated: false,
                                };
                                if e_start < e_end {
                                    run_layering_edge_range(
                                        e_start, e_end, edge_src, edge_dst, &mut ctx,
                                    );
                                }
                                (ctx.chains, ctx.truncated)
                            }));
                        }
                        let mut out = Vec::with_capacity(handles.len());
                        for h in handles {
                            let res = h.join().map_err(|_| AmlgraphError::IoError {
                                context: "MotifDetector::detect_layering_chains".to_string(),
                                message: "worker thread terminated unexpectedly".to_string(),
                            })?;
                            out.push(res);
                        }
                        Ok(out)
                    })?;

                for (block_chains, block_trunc) in wave_results {
                    if merged.len() + block_chains.len() <= cap {
                        merged.extend(block_chains);
                        if block_trunc {
                            truncated = true;
                            break;
                        }
                    } else {
                        let take = cap.saturating_sub(merged.len());
                        merged.extend(block_chains.into_iter().take(take));
                        truncated = true;
                        break;
                    }
                }
                wave_start = wave_end;
            }
            (merged, truncated)
        } else {
            let num_blocks = (threads * 4).min(m);
            let block_size = m.div_ceil(num_blocks);
            let mut block_outputs: Vec<Vec<LayeringChain>> = vec![Vec::new(); num_blocks];

            thread::scope(|scope| -> Result<()> {
                let mut handles = Vec::with_capacity(threads);
                for tid in 0..threads {
                    handles.push(scope.spawn(move || {
                        let mut ctx = LayeringDfsCtx {
                            out_offsets,
                            out_edge_ids,
                            out_targets,
                            config,
                            all_amounts,
                            all_timestamps,
                            on_path: vec![false; n],
                            path_vertices: Vec::with_capacity(config.max_hops + 1),
                            path_edges: Vec::with_capacity(config.max_hops),
                            chains: Vec::new(),
                            truncated: false,
                        };
                        let mut local_blocks: Vec<(usize, Vec<LayeringChain>)> = Vec::new();
                        let mut b = tid;
                        while b < num_blocks {
                            let e_start = b * block_size;
                            let e_end = (e_start + block_size).min(m);
                            ctx.chains.clear();
                            if e_start < e_end {
                                run_layering_edge_range(
                                    e_start, e_end, edge_src, edge_dst, &mut ctx,
                                );
                            }
                            local_blocks.push((b, std::mem::take(&mut ctx.chains)));
                            b += threads;
                        }
                        local_blocks
                    }));
                }
                for h in handles {
                    let local_blocks = h.join().map_err(|_| AmlgraphError::IoError {
                        context: "MotifDetector::detect_layering_chains".to_string(),
                        message: "worker thread terminated unexpectedly".to_string(),
                    })?;
                    for (b, ch) in local_blocks {
                        block_outputs[b] = ch;
                    }
                }
                Ok(())
            })?;

            let total_len: usize = block_outputs.iter().map(Vec::len).sum();
            let mut merged = Vec::with_capacity(total_len);
            for mut ch in block_outputs {
                merged.append(&mut ch);
            }
            (merged, false)
        };

        let mut count_by_hops: Vec<(usize, usize)> = (config.min_hops..=config.max_hops)
            .map(|h| (h, 0_usize))
            .collect();
        let mut origin_counts = vec![0_usize; n];
        let mut intermediary_counts = vec![0_usize; n];
        let mut terminal_counts = vec![0_usize; n];

        for chain in &chains {
            let hops = chain.edge_ids.len();
            if hops >= config.min_hops && hops <= config.max_hops {
                count_by_hops[hops - config.min_hops].1 += 1;
            }
            if let Some(&orig) = chain.vertices.first() {
                origin_counts[orig] += 1;
            }
            if let Some(&term) = chain.vertices.last() {
                terminal_counts[term] += 1;
            }
            if chain.vertices.len() > 2 {
                for &mid in &chain.vertices[1..chain.vertices.len() - 1] {
                    intermediary_counts[mid] += 1;
                }
            }
        }

        let total_chains = chains.len();
        Ok(LayeringReport {
            chains,
            count_by_hops,
            total_chains,
            origin_counts,
            intermediary_counts,
            terminal_counts,
            truncated,
        })
    }
}

fn resolve_motif_threads(requested: usize, max_useful: usize) -> usize {
    if max_useful <= 1 {
        return 1;
    }
    let avail = if requested == 0 {
        thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    } else {
        requested
    };
    avail.max(1).min(max_useful)
}

fn run_layering_edge_range(
    e_start: usize,
    e_end: usize,
    edge_src: &[usize],
    edge_dst: &[usize],
    ctx: &mut LayeringDfsCtx<'_>,
) {
    for e0 in e_start..e_end {
        if ctx.truncated {
            break;
        }
        let w0 = ctx.all_amounts[e0];
        if w0 < ctx.config.min_initial_amount {
            continue;
        }
        let v0 = edge_src[e0];
        let v1 = edge_dst[e0];
        if v0 == v1 {
            continue;
        }
        let t0 = ctx.all_timestamps[e0];

        ctx.path_vertices.clear();
        ctx.path_vertices.push(v0);
        ctx.path_vertices.push(v1);
        ctx.path_edges.clear();
        ctx.path_edges.push(e0);
        ctx.on_path[v0] = true;
        ctx.on_path[v1] = true;

        dfs_layering(ctx, v1, t0, t0, w0, w0);

        ctx.on_path[v0] = false;
        ctx.on_path[v1] = false;
    }
}

struct SimpleAdjacency {
    out_offsets: Vec<usize>,
    out_targets: Vec<usize>,
    in_offsets: Vec<usize>,
    in_sources: Vec<usize>,
}

fn build_simple_adjacency(graph: &TransactionGraph) -> SimpleAdjacency {
    let n = graph.num_vertices();
    let g_out_offsets = graph.out_offsets_slice();
    let g_out_targets = graph.out_targets_slice();
    let mut out_offsets = Vec::with_capacity(n + 1);
    let mut out_targets = Vec::with_capacity(graph.num_edges());
    let mut in_deg = vec![0_usize; n];
    let mut scratch = Vec::with_capacity(32);

    out_offsets.push(0);
    for u in 0..n {
        scratch.clear();
        for &v in &g_out_targets[g_out_offsets[u]..g_out_offsets[u + 1]] {
            if v != u {
                scratch.push(v);
            }
        }
        scratch.sort_unstable();
        scratch.dedup();
        for &v in &scratch {
            out_targets.push(v);
            in_deg[v] += 1;
        }
        out_offsets.push(out_targets.len());
    }

    let mut in_offsets = Vec::with_capacity(n + 1);
    in_offsets.push(0);
    for v in 0..n {
        in_offsets.push(in_offsets[v] + in_deg[v]);
    }

    let mut in_sources = vec![0_usize; out_targets.len()];
    let mut cursor = in_offsets[..n].to_vec();
    for u in 0..n {
        for &v in &out_targets[out_offsets[u]..out_offsets[u + 1]] {
            let pos = cursor[v];
            in_sources[pos] = u;
            cursor[v] = pos + 1;
        }
    }

    SimpleAdjacency {
        out_offsets,
        out_targets,
        in_offsets,
        in_sources,
    }
}

struct SimpleCycleDfsCtx<'a> {
    adj: &'a SimpleAdjacency,
    config: &'a CycleConfig,
    root: usize,
    epoch: u32,
    dist_epoch: &'a [u32],
    dist_val: &'a [u32],
    on_path: &'a mut [bool],
    path: &'a mut Vec<usize>,
    cycles: &'a mut Vec<DetectedCycle>,
    truncated: bool,
}

#[allow(clippy::too_many_arguments)]
fn run_simple_cycle_range(
    v_start: usize,
    v_end: usize,
    adj: &SimpleAdjacency,
    config: &CycleConfig,
    dist_epoch: &mut [u32],
    dist_val: &mut [u32],
    epoch: &mut u32,
    bfs_queue: &mut Vec<usize>,
    on_path: &mut [bool],
    path: &mut Vec<usize>,
    cycles: &mut Vec<DetectedCycle>,
) -> bool {
    let mut truncated = false;
    let max_back_dist = u32::try_from(config.max_length - 1).unwrap_or(u32::MAX);

    for v0 in v_start..v_end {
        if truncated {
            break;
        }
        let out_slice = &adj.out_targets[adj.out_offsets[v0]..adj.out_offsets[v0 + 1]];
        let in_slice = &adj.in_sources[adj.in_offsets[v0]..adj.in_offsets[v0 + 1]];

        if out_slice.last().copied().unwrap_or(0) <= v0
            || in_slice.last().copied().unwrap_or(0) <= v0
        {
            continue;
        }

        if *epoch == u32::MAX {
            dist_epoch.fill(0);
            *epoch = 1;
        } else {
            *epoch += 1;
        }
        let cur_epoch = *epoch;

        bfs_queue.clear();
        dist_epoch[v0] = cur_epoch;
        dist_val[v0] = 0;
        bfs_queue.push(v0);

        let mut head = 0_usize;
        while head < bfs_queue.len() {
            let cur = bfs_queue[head];
            head += 1;
            let d = dist_val[cur];
            if d >= max_back_dist {
                continue;
            }
            let preds = &adj.in_sources[adj.in_offsets[cur]..adj.in_offsets[cur + 1]];
            let start = preds.partition_point(|&p| p <= v0);
            for &p in &preds[start..] {
                if dist_epoch[p] != cur_epoch {
                    dist_epoch[p] = cur_epoch;
                    dist_val[p] = d + 1;
                    bfs_queue.push(p);
                }
            }
        }

        on_path[v0] = true;
        path.clear();
        path.push(v0);

        let mut ctx = SimpleCycleDfsCtx {
            adj,
            config,
            root: v0,
            epoch: cur_epoch,
            dist_epoch,
            dist_val,
            on_path,
            path,
            cycles,
            truncated: false,
        };
        dfs_simple_cycle(&mut ctx, v0);
        truncated = ctx.truncated;
        on_path[v0] = false;
    }

    truncated
}

fn detect_cycles_topological(
    graph: &TransactionGraph,
    config: &CycleConfig,
    num_threads: usize,
) -> Result<CycleReport> {
    let n = graph.num_vertices();
    let adj = build_simple_adjacency(graph);

    let threads = if n >= 1024 {
        resolve_motif_threads(num_threads, n / 256)
    } else {
        1
    };

    let (cycles, truncated) = if threads <= 1 {
        let mut dist_epoch = vec![0_u32; n];
        let mut dist_val = vec![0_u32; n];
        let mut epoch = 0_u32;
        let mut bfs_queue: Vec<usize> = Vec::with_capacity(256);
        let mut on_path = vec![false; n];
        let mut path = Vec::with_capacity(config.max_length);
        let mut cycles = Vec::new();
        let truncated = run_simple_cycle_range(
            0,
            n,
            &adj,
            config,
            &mut dist_epoch,
            &mut dist_val,
            &mut epoch,
            &mut bfs_queue,
            &mut on_path,
            &mut path,
            &mut cycles,
        );
        (cycles, truncated)
    } else if let Some(cap) = config.max_cycles {
        let num_blocks = (threads * 8).min(n);
        let block_size = n.div_ceil(num_blocks);
        let adj_ref = &adj;
        let mut merged: Vec<DetectedCycle> = Vec::new();
        let mut truncated = false;
        let mut wave_start = 0_usize;

        while wave_start < num_blocks && !truncated {
            let wave_end = (wave_start + threads).min(num_blocks);
            let remaining = cap.saturating_sub(merged.len());
            let wave_cfg = CycleConfig {
                max_cycles: Some(remaining),
                ..*config
            };
            let wave_results = thread::scope(|scope| -> Result<Vec<(Vec<DetectedCycle>, bool)>> {
                let mut handles = Vec::with_capacity(wave_end - wave_start);
                for b in wave_start..wave_end {
                    let v_start = b * block_size;
                    let v_end = (v_start + block_size).min(n);
                    handles.push(scope.spawn(move || {
                        let mut dist_epoch = vec![0_u32; n];
                        let mut dist_val = vec![0_u32; n];
                        let mut epoch = 0_u32;
                        let mut bfs_queue: Vec<usize> = Vec::with_capacity(256);
                        let mut on_path = vec![false; n];
                        let mut path = Vec::with_capacity(wave_cfg.max_length);
                        let mut local_cycles = Vec::new();
                        let local_trunc = if v_start < v_end {
                            run_simple_cycle_range(
                                v_start,
                                v_end,
                                adj_ref,
                                &wave_cfg,
                                &mut dist_epoch,
                                &mut dist_val,
                                &mut epoch,
                                &mut bfs_queue,
                                &mut on_path,
                                &mut path,
                                &mut local_cycles,
                            )
                        } else {
                            false
                        };
                        (local_cycles, local_trunc)
                    }));
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    let res = h.join().map_err(|_| AmlgraphError::IoError {
                        context: "MotifDetector::detect_cycles_topological".to_string(),
                        message: "worker thread terminated unexpectedly".to_string(),
                    })?;
                    out.push(res);
                }
                Ok(out)
            })?;

            for (block_cycles, block_trunc) in wave_results {
                if merged.len() + block_cycles.len() <= cap {
                    merged.extend(block_cycles);
                    if block_trunc {
                        truncated = true;
                        break;
                    }
                } else {
                    let take = cap.saturating_sub(merged.len());
                    merged.extend(block_cycles.into_iter().take(take));
                    truncated = true;
                    break;
                }
            }
            wave_start = wave_end;
        }
        (merged, truncated)
    } else {
        // Round-robin fine blocks balance work across smaller v0 (larger induced subgraph) vs larger v0.
        let num_blocks = (threads * 8).min(n);
        let block_size = n.div_ceil(num_blocks);
        let mut block_outputs: Vec<Vec<DetectedCycle>> = vec![Vec::new(); num_blocks];
        let adj_ref = &adj;

        thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(threads);
            for tid in 0..threads {
                handles.push(scope.spawn(move || {
                    let mut dist_epoch = vec![0_u32; n];
                    let mut dist_val = vec![0_u32; n];
                    let mut epoch = 0_u32;
                    let mut bfs_queue: Vec<usize> = Vec::with_capacity(256);
                    let mut on_path = vec![false; n];
                    let mut path = Vec::with_capacity(config.max_length);
                    let mut local_blocks: Vec<(usize, Vec<DetectedCycle>)> = Vec::new();
                    let mut b = tid;
                    while b < num_blocks {
                        let v_start = b * block_size;
                        let v_end = (v_start + block_size).min(n);
                        let mut local_cycles = Vec::new();
                        if v_start < v_end {
                            let _ = run_simple_cycle_range(
                                v_start,
                                v_end,
                                adj_ref,
                                config,
                                &mut dist_epoch,
                                &mut dist_val,
                                &mut epoch,
                                &mut bfs_queue,
                                &mut on_path,
                                &mut path,
                                &mut local_cycles,
                            );
                        }
                        local_blocks.push((b, local_cycles));
                        b += threads;
                    }
                    local_blocks
                }));
            }
            for h in handles {
                let local_blocks = h.join().map_err(|_| AmlgraphError::IoError {
                    context: "MotifDetector::detect_cycles_topological".to_string(),
                    message: "worker thread terminated unexpectedly".to_string(),
                })?;
                for (b, cyc) in local_blocks {
                    block_outputs[b] = cyc;
                }
            }
            Ok(())
        })?;

        let total_len: usize = block_outputs.iter().map(Vec::len).sum();
        let mut merged = Vec::with_capacity(total_len);
        for mut cyc in block_outputs {
            merged.append(&mut cyc);
        }
        (merged, false)
    };

    Ok(assemble_cycle_report(n, config, cycles, truncated))
}

fn dfs_simple_cycle(ctx: &mut SimpleCycleDfsCtx<'_>, u: usize) {
    if ctx.truncated {
        return;
    }
    let depth = ctx.path.len();
    let succs = &ctx.adj.out_targets[ctx.adj.out_offsets[u]..ctx.adj.out_offsets[u + 1]];
    let start = succs.partition_point(|&w| w < ctx.root);

    for &w in &succs[start..] {
        if w == ctx.root {
            if depth >= ctx.config.min_length && depth <= ctx.config.max_length {
                if let Some(cap) = ctx.config.max_cycles {
                    if ctx.cycles.len() >= cap {
                        ctx.truncated = true;
                        return;
                    }
                }
                ctx.cycles.push(DetectedCycle {
                    vertices: ctx.path.clone(),
                    edge_ids: Vec::new(),
                    length: depth,
                    min_amount: 0.0,
                    total_amount: 0.0,
                    duration_seconds: 0,
                });
            }
        } else if depth < ctx.config.max_length
            && !ctx.on_path[w]
            && ctx.dist_epoch[w] == ctx.epoch
            && depth + (ctx.dist_val[w] as usize) <= ctx.config.max_length
        {
            ctx.on_path[w] = true;
            ctx.path.push(w);
            dfs_simple_cycle(ctx, w);
            ctx.path.pop();
            ctx.on_path[w] = false;
            if ctx.truncated {
                return;
            }
        }
    }
}

struct TemporalCycleDfsCtx<'a> {
    out_offsets: &'a [usize],
    out_edge_ids: &'a [usize],
    out_targets: &'a [usize],
    config: &'a CycleConfig,
    all_amounts: &'a [f64],
    all_timestamps: &'a [i64],
    on_path: Vec<bool>,
    path_vertices: Vec<usize>,
    path_edges: Vec<usize>,
    cycles: Vec<DetectedCycle>,
    truncated: bool,
}

fn run_temporal_cycle_range(
    e_start: usize,
    e_end: usize,
    edge_src: &[usize],
    edge_dst: &[usize],
    ctx: &mut TemporalCycleDfsCtx<'_>,
) {
    for e0 in e_start..e_end {
        if ctx.truncated {
            break;
        }
        let w0 = ctx.all_amounts[e0];
        if w0 < ctx.config.min_amount {
            continue;
        }
        let v0 = edge_src[e0];
        let v1 = edge_dst[e0];
        if v0 == v1 {
            continue;
        }
        let t0 = ctx.all_timestamps[e0];
        let max_ts = ctx
            .config
            .max_window_seconds
            .map(|win| t0.saturating_add(win));

        ctx.path_vertices.clear();
        ctx.path_vertices.push(v0);
        ctx.path_vertices.push(v1);
        ctx.path_edges.clear();
        ctx.path_edges.push(e0);
        ctx.on_path[v1] = true;

        dfs_temporal_cycle(ctx, v0, e0, t0, max_ts, v1, t0, w0);

        ctx.on_path[v1] = false;
    }
}

fn detect_cycles_temporal(
    graph: &TransactionGraph,
    config: &CycleConfig,
    num_threads: usize,
) -> Result<CycleReport> {
    let n = graph.num_vertices();
    let m = graph.num_edges();
    let all_amounts = graph.all_amounts();
    let all_timestamps = graph.all_timestamps();
    let edge_src = graph.edge_src_slice();
    let edge_dst = graph.edge_dst_slice();
    let out_offsets = graph.out_offsets_slice();
    let out_edge_ids = graph.out_edge_ids_slice();
    let out_targets = graph.out_targets_slice();

    let threads = if m >= 4096 {
        resolve_motif_threads(num_threads, m / 1024)
    } else {
        1
    };

    let (cycles, truncated) = if threads <= 1 {
        let mut ctx = TemporalCycleDfsCtx {
            out_offsets,
            out_edge_ids,
            out_targets,
            config,
            all_amounts,
            all_timestamps,
            on_path: vec![false; n],
            path_vertices: Vec::with_capacity(config.max_length),
            path_edges: Vec::with_capacity(config.max_length),
            cycles: Vec::new(),
            truncated: false,
        };
        run_temporal_cycle_range(0, m, edge_src, edge_dst, &mut ctx);
        (ctx.cycles, ctx.truncated)
    } else if let Some(cap) = config.max_cycles {
        let num_blocks = (threads * 4).min(m);
        let block_size = m.div_ceil(num_blocks);
        let mut merged: Vec<DetectedCycle> = Vec::new();
        let mut truncated = false;
        let mut wave_start = 0_usize;

        while wave_start < num_blocks && !truncated {
            let wave_end = (wave_start + threads).min(num_blocks);
            let remaining = cap.saturating_sub(merged.len());
            let wave_cfg = CycleConfig {
                max_cycles: Some(remaining),
                ..*config
            };
            let wave_results = thread::scope(|scope| -> Result<Vec<(Vec<DetectedCycle>, bool)>> {
                let mut handles = Vec::with_capacity(wave_end - wave_start);
                for b in wave_start..wave_end {
                    let e_start = b * block_size;
                    let e_end = (e_start + block_size).min(m);
                    handles.push(scope.spawn(move || {
                        let mut ctx = TemporalCycleDfsCtx {
                            out_offsets,
                            out_edge_ids,
                            out_targets,
                            config: &wave_cfg,
                            all_amounts,
                            all_timestamps,
                            on_path: vec![false; n],
                            path_vertices: Vec::with_capacity(wave_cfg.max_length),
                            path_edges: Vec::with_capacity(wave_cfg.max_length),
                            cycles: Vec::new(),
                            truncated: false,
                        };
                        if e_start < e_end {
                            run_temporal_cycle_range(e_start, e_end, edge_src, edge_dst, &mut ctx);
                        }
                        (ctx.cycles, ctx.truncated)
                    }));
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    let res = h.join().map_err(|_| AmlgraphError::IoError {
                        context: "MotifDetector::detect_cycles_temporal".to_string(),
                        message: "worker thread terminated unexpectedly".to_string(),
                    })?;
                    out.push(res);
                }
                Ok(out)
            })?;

            for (block_cycles, block_trunc) in wave_results {
                if merged.len() + block_cycles.len() <= cap {
                    merged.extend(block_cycles);
                    if block_trunc {
                        truncated = true;
                        break;
                    }
                } else {
                    let take = cap.saturating_sub(merged.len());
                    merged.extend(block_cycles.into_iter().take(take));
                    truncated = true;
                    break;
                }
            }
            wave_start = wave_end;
        }
        (merged, truncated)
    } else {
        let num_blocks = (threads * 4).min(m);
        let block_size = m.div_ceil(num_blocks);
        let mut block_outputs: Vec<Vec<DetectedCycle>> = vec![Vec::new(); num_blocks];

        thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(threads);
            for tid in 0..threads {
                handles.push(scope.spawn(move || {
                    let mut ctx = TemporalCycleDfsCtx {
                        out_offsets,
                        out_edge_ids,
                        out_targets,
                        config,
                        all_amounts,
                        all_timestamps,
                        on_path: vec![false; n],
                        path_vertices: Vec::with_capacity(config.max_length),
                        path_edges: Vec::with_capacity(config.max_length),
                        cycles: Vec::new(),
                        truncated: false,
                    };
                    let mut local_blocks: Vec<(usize, Vec<DetectedCycle>)> = Vec::new();
                    let mut b = tid;
                    while b < num_blocks {
                        let e_start = b * block_size;
                        let e_end = (e_start + block_size).min(m);
                        ctx.cycles.clear();
                        if e_start < e_end {
                            run_temporal_cycle_range(e_start, e_end, edge_src, edge_dst, &mut ctx);
                        }
                        local_blocks.push((b, std::mem::take(&mut ctx.cycles)));
                        b += threads;
                    }
                    local_blocks
                }));
            }
            for h in handles {
                let local_blocks = h.join().map_err(|_| AmlgraphError::IoError {
                    context: "MotifDetector::detect_cycles_temporal".to_string(),
                    message: "worker thread terminated unexpectedly".to_string(),
                })?;
                for (b, cyc) in local_blocks {
                    block_outputs[b] = cyc;
                }
            }
            Ok(())
        })?;

        let total_len: usize = block_outputs.iter().map(Vec::len).sum();
        let mut merged = Vec::with_capacity(total_len);
        for mut cyc in block_outputs {
            merged.append(&mut cyc);
        }
        (merged, false)
    };

    Ok(assemble_cycle_report(n, config, cycles, truncated))
}

#[allow(clippy::too_many_arguments)]
fn dfs_temporal_cycle(
    ctx: &mut TemporalCycleDfsCtx<'_>,
    root: usize,
    e0: usize,
    t0: i64,
    max_ts: Option<i64>,
    u: usize,
    t_prev: i64,
    w_prev: f64,
) {
    if ctx.truncated {
        return;
    }

    let depth = ctx.path_edges.len();
    let o_start = ctx.out_offsets[u];
    let o_end = ctx.out_offsets[u + 1];
    let out_eids = &ctx.out_edge_ids[o_start..o_end];
    let out_dsts = &ctx.out_targets[o_start..o_end];

    let lo = out_eids.partition_point(|&eid| ctx.all_timestamps[eid] < t_prev);
    let hi = match max_ts {
        Some(mt) => out_eids.partition_point(|&eid| ctx.all_timestamps[eid] <= mt),
        None => out_eids.len(),
    };

    let min_w = w_prev * (ctx.config.min_retention_ratio * (1.0 - 1.0e-12));
    let max_w = w_prev * (ctx.config.max_retention_ratio * (1.0 + 1.0e-12));

    for idx in lo..hi {
        let eid = out_eids[idx];
        let w_node = out_dsts[idx];
        let amount = ctx.all_amounts[eid];
        if amount < ctx.config.min_amount || amount < min_w || amount > max_w {
            continue;
        }
        let ratio = amount / w_prev;
        if ratio < ctx.config.min_retention_ratio || ratio > ctx.config.max_retention_ratio {
            continue;
        }
        let ts = ctx.all_timestamps[eid];

        if w_node == root {
            let cycle_len = depth + 1;
            if cycle_len >= ctx.config.min_length && cycle_len <= ctx.config.max_length {
                // Canonical deduplication for equal-timestamp cycles:
                // Another cyclic rotation starting at e_k (k >= 1) is valid iff ALL timestamps
                // equal t0 AND the wrap-around transition e_{L-1} -> e_0 satisfies hop retention.
                // When that holds, all L rotations are valid and we emit strictly when e0 is
                // the minimum edge ID; otherwise e0 is already the unique valid starting edge.
                if ts == t0 {
                    let wrap_ratio = ctx.all_amounts[e0] / amount;
                    if wrap_ratio >= ctx.config.min_retention_ratio
                        && wrap_ratio <= ctx.config.max_retention_ratio
                        && (eid < e0 || ctx.path_edges.iter().skip(1).any(|&prev_e| prev_e < e0))
                    {
                        continue;
                    }
                }
                if let Some(cap) = ctx.config.max_cycles {
                    if ctx.cycles.len() >= cap {
                        ctx.truncated = true;
                        return;
                    }
                }
                let mut edge_ids = Vec::with_capacity(cycle_len);
                edge_ids.extend_from_slice(&ctx.path_edges);
                edge_ids.push(eid);

                let mut min_amt = f64::INFINITY;
                let mut sum_amt = NeumaierSum::new();
                for &ce in &edge_ids {
                    let a = ctx.all_amounts[ce];
                    if a < min_amt {
                        min_amt = a;
                    }
                    sum_amt.add(a);
                }

                ctx.cycles.push(DetectedCycle {
                    vertices: ctx.path_vertices.clone(),
                    edge_ids,
                    length: cycle_len,
                    min_amount: min_amt,
                    total_amount: sum_amt.total(),
                    duration_seconds: ts.saturating_sub(t0),
                });
            }
        } else if depth + 1 < ctx.config.max_length && !ctx.on_path[w_node] {
            ctx.on_path[w_node] = true;
            ctx.path_vertices.push(w_node);
            ctx.path_edges.push(eid);
            dfs_temporal_cycle(ctx, root, e0, t0, max_ts, w_node, ts, amount);
            ctx.path_edges.pop();
            ctx.path_vertices.pop();
            ctx.on_path[w_node] = false;
            if ctx.truncated {
                return;
            }
        }
    }
}

fn assemble_cycle_report(
    num_vertices: usize,
    config: &CycleConfig,
    cycles: Vec<DetectedCycle>,
    truncated: bool,
) -> CycleReport {
    let mut count_by_length: Vec<(usize, usize)> = (config.min_length..=config.max_length)
        .map(|len| (len, 0_usize))
        .collect();
    let mut per_vertex_participation = vec![0_usize; num_vertices];

    for cycle in &cycles {
        if cycle.length >= config.min_length && cycle.length <= config.max_length {
            count_by_length[cycle.length - config.min_length].1 += 1;
        }
        for &v in &cycle.vertices {
            per_vertex_participation[v] += 1;
        }
    }

    let total_cycles = cycles.len();
    CycleReport {
        cycles,
        count_by_length,
        total_cycles,
        per_vertex_participation,
        truncated,
    }
}

struct LayeringDfsCtx<'a> {
    out_offsets: &'a [usize],
    out_edge_ids: &'a [usize],
    out_targets: &'a [usize],
    config: &'a LayeringConfig,
    all_amounts: &'a [f64],
    all_timestamps: &'a [i64],
    on_path: Vec<bool>,
    path_vertices: Vec<usize>,
    path_edges: Vec<usize>,
    chains: Vec<LayeringChain>,
    truncated: bool,
}

fn dfs_layering(
    ctx: &mut LayeringDfsCtx<'_>,
    u: usize,
    t0: i64,
    t_prev: i64,
    w0: f64,
    w_prev: f64,
) {
    if ctx.truncated {
        return;
    }

    let hops = ctx.path_edges.len();
    if hops >= ctx.config.min_hops {
        let cum_ret = w_prev / w0;
        if cum_ret >= ctx.config.min_cumulative_retention
            && cum_ret <= ctx.config.max_cumulative_retention
        {
            if let Some(cap) = ctx.config.max_chains {
                if ctx.chains.len() >= cap {
                    ctx.truncated = true;
                    return;
                }
            }
            ctx.chains.push(LayeringChain {
                vertices: ctx.path_vertices.clone(),
                edge_ids: ctx.path_edges.clone(),
                initial_amount: w0,
                terminal_amount: w_prev,
                cumulative_retention: cum_ret,
                start_timestamp: t0,
                end_timestamp: t_prev,
            });
        }
    }

    if hops >= ctx.config.max_hops {
        return;
    }

    let max_hop_t = t_prev.saturating_add(ctx.config.max_hop_delay_seconds);
    let max_total_t = t0.saturating_add(ctx.config.max_total_duration_seconds);
    let max_t = max_hop_t.min(max_total_t);

    let o_start = ctx.out_offsets[u];
    let o_end = ctx.out_offsets[u + 1];
    let out_eids = &ctx.out_edge_ids[o_start..o_end];
    let out_dsts = &ctx.out_targets[o_start..o_end];
    let lo = out_eids.partition_point(|&eid| ctx.all_timestamps[eid] < t_prev);
    let hi = out_eids.partition_point(|&eid| ctx.all_timestamps[eid] <= max_t);

    let min_w = w_prev * (ctx.config.min_hop_retention * (1.0 - 1.0e-12));
    let max_w = w_prev * (ctx.config.max_hop_retention * (1.0 + 1.0e-12));

    for idx in lo..hi {
        let eid = out_eids[idx];
        let w_node = out_dsts[idx];
        if ctx.on_path[w_node] {
            continue;
        }
        let amount = ctx.all_amounts[eid];
        if amount < min_w || amount > max_w {
            continue;
        }
        let hop_ret = amount / w_prev;
        if hop_ret < ctx.config.min_hop_retention || hop_ret > ctx.config.max_hop_retention {
            continue;
        }
        let ts = ctx.all_timestamps[eid];

        ctx.on_path[w_node] = true;
        ctx.path_vertices.push(w_node);
        ctx.path_edges.push(eid);
        dfs_layering(ctx, w_node, t0, ts, w0, amount);
        ctx.path_edges.pop();
        ctx.path_vertices.pop();
        ctx.on_path[w_node] = false;
        if ctx.truncated {
            return;
        }
    }
}
