//! Integrated AML per-account feature extraction combining transaction graph topology,
//! structuring motifs, cycle/layering participation, PageRank/PPR risk, and Benford deviation.
//!
//! Reference: `docs/MATH_SPEC.md`, Section 7; Weber et al. (2019).

use std::thread;

use crate::benford::first_digit_mad_from_edge_slices;
use crate::error::{AmlgraphError, Result};
use crate::graph::TransactionGraph;
use crate::iforest::FeatureMatrix;
use crate::linalg::WelfordStats;
use crate::motifs::{CycleConfig, CycleReport, LayeringConfig, LayeringReport, MotifDetector};
use crate::pagerank::{
    PageRankConfig, PageRankResult, PageRankSolver, PprSeed, PreparedPageRankGraph,
};
use crate::structuring::{StructuringConfig, StructuringDetector, StructuringReport};

/// Fixed row-block granularity for thread-invariant parallel Welford standardization.
const STANDARDIZE_BLOCK_ROWS: usize = 4096;
/// Degree threshold below which stack dedup avoids touching an $O(V)$ epoch array.
const SMALL_DEGREE_CP_LIMIT: usize = 32;

/// Canonical 16-feature AML schema constructed per account (see `docs/MATH_SPEC.md`, Section 7).
pub const AML_FEATURE_NAMES: [&str; 16] = [
    "log_out_degree",
    "log_in_degree",
    "log_out_volume",
    "log_in_volume",
    "net_flow_imbalance",
    "counterparty_concentration",
    "log_mean_out_amount",
    "log_std_out_amount",
    "log_mean_in_amount",
    "fan_in_structuring_count",
    "fan_out_structuring_count",
    "max_structuring_intensity",
    "cycle_participation",
    "layering_participation",
    "log_pagerank",
    "log_ppr_risk",
];

/// Configuration for building the end-to-end AML account [`FeatureMatrix`].
#[derive(Debug, Clone, PartialEq)]
pub struct FeaturePipelineConfig {
    /// Apply Welford z-score column standardization ($ddof = 1$) after feature extraction.
    pub standardize: bool,
    /// Minimum account transaction count required to compute local Benford $D_1$ MAD fallback.
    pub min_tx_for_benford: usize,
    /// Structuring detection configuration.
    pub structuring: StructuringConfig,
    /// Bounded cycle enumeration configuration.
    pub cycles: CycleConfig,
    /// Bounded layering chain detection configuration.
    pub layering: LayeringConfig,
    /// PageRank and Personalized PageRank solver configuration.
    pub pagerank: PageRankConfig,
}

impl Default for FeaturePipelineConfig {
    fn default() -> Self {
        Self {
            standardize: false,
            min_tx_for_benford: 20,
            structuring: StructuringConfig::default(),
            cycles: CycleConfig::default(),
            layering: LayeringConfig::default(),
            pagerank: PageRankConfig::default(),
        }
    }
}

impl FeaturePipelineConfig {
    /// Validates all nested sub-pipeline configurations.
    pub fn validate(&self) -> Result<()> {
        if self.min_tx_for_benford == 0 {
            return Err(AmlgraphError::invalid_param(
                "min_tx_for_benford",
                "must be >= 1",
            ));
        }
        self.structuring.validate()?;
        self.cycles.validate()?;
        self.layering.validate()?;
        self.pagerank.validate()?;
        Ok(())
    }
}

/// Builder translating a [`TransactionGraph`] and optional flagged seeds into a [`FeatureMatrix`].
#[derive(Debug, Clone, Copy, Default)]
pub struct AccountFeatureBuilder;

impl AccountFeatureBuilder {
    /// Extracts the $V \times 16$ AML feature matrix for downstream Isolation Forest scoring.
    pub fn build_feature_matrix(
        graph: &TransactionGraph,
        ppr_seeds: &[PprSeed],
        config: &FeaturePipelineConfig,
    ) -> Result<FeatureMatrix> {
        config.validate()?;
        let n = graph.num_vertices();
        if n == 0 {
            return Err(AmlgraphError::EmptyGraph {
                context: "AccountFeatureBuilder::build_feature_matrix".to_string(),
            });
        }

        let threads = config.pagerank.num_threads;
        let structuring =
            StructuringDetector::detect_with_threads(graph, &config.structuring, threads)?;
        let cycles = MotifDetector::detect_cycles_with_threads(graph, &config.cycles, threads)?;
        let layering =
            MotifDetector::detect_layering_chains_with_threads(graph, &config.layering, threads)?;
        let (pagerank, ppr) = if !ppr_seeds.is_empty() {
            let prepared = PreparedPageRankGraph::prepare(
                graph,
                config.pagerank.weight_mode,
                config.pagerank.num_threads,
            )?;
            let pr = prepared.pagerank(&config.pagerank)?;
            let ppr_res = prepared.personalized_pagerank(ppr_seeds, &config.pagerank)?;
            (pr, Some(ppr_res))
        } else {
            (PageRankSolver::pagerank(graph, &config.pagerank)?, None)
        };

        Self::build_feature_matrix_from_reports(
            graph,
            &structuring,
            &cycles,
            &layering,
            &pagerank,
            ppr.as_ref(),
            config,
        )
    }

    /// Assembles the $V \times 16$ AML feature matrix directly from precomputed graph analytics
    /// reports without repeating structuring, motif, or PageRank passes.
    pub fn build_feature_matrix_from_reports(
        graph: &TransactionGraph,
        structuring: &StructuringReport,
        cycles: &CycleReport,
        layering: &LayeringReport,
        pagerank: &PageRankResult,
        ppr: Option<&PageRankResult>,
        config: &FeaturePipelineConfig,
    ) -> Result<FeatureMatrix> {
        config.validate()?;
        let n = graph.num_vertices();
        if n == 0 {
            return Err(AmlgraphError::EmptyGraph {
                context: "AccountFeatureBuilder::build_feature_matrix_from_reports".to_string(),
            });
        }
        validate_report_len(
            structuring.fan_in_edge_counts.len(),
            n,
            "structuring.fan_in",
        )?;
        validate_report_len(
            structuring.fan_out_edge_counts.len(),
            n,
            "structuring.fan_out",
        )?;
        validate_report_len(
            structuring.max_intensity_per_vertex.len(),
            n,
            "structuring.max_intensity",
        )?;
        validate_report_len(
            cycles.per_vertex_participation.len(),
            n,
            "cycles.participation",
        )?;
        validate_report_len(layering.origin_counts.len(), n, "layering.origin")?;
        validate_report_len(
            layering.intermediary_counts.len(),
            n,
            "layering.intermediary",
        )?;
        validate_report_len(layering.terminal_counts.len(), n, "layering.terminal")?;
        validate_report_len(pagerank.scores.len(), n, "pagerank.scores")?;
        if let Some(ppr_res) = ppr {
            validate_report_len(ppr_res.scores.len(), n, "ppr.scores")?;
        }

        let num_cols = AML_FEATURE_NAMES.len();
        let mut data = vec![0.0_f64; n * num_cols];

        let threads = resolve_feature_threads(config.pagerank.num_threads, n);
        let ppr_scores = ppr.map(|p| p.scores.as_slice());

        if threads <= 1 {
            fill_feature_rows(
                0,
                n,
                graph,
                structuring,
                cycles,
                layering,
                &pagerank.scores,
                ppr_scores,
                config.min_tx_for_benford,
                &mut data,
            );
        } else {
            let chunk_rows = n.div_ceil(threads);
            let chunk_elems = chunk_rows * num_cols;
            thread::scope(|scope| {
                for (block_idx, chunk_data) in data.chunks_mut(chunk_elems).enumerate() {
                    let v_start = block_idx * chunk_rows;
                    let v_end = (v_start + chunk_data.len() / num_cols).min(n);
                    scope.spawn(move || {
                        fill_feature_rows(
                            v_start,
                            v_end,
                            graph,
                            structuring,
                            cycles,
                            layering,
                            &pagerank.scores,
                            ppr_scores,
                            config.min_tx_for_benford,
                            chunk_data,
                        );
                    });
                }
            });
        }

        if config.standardize {
            standardize_row_major_parallel(&mut data, n, num_cols, threads);
        }

        let col_names = AML_FEATURE_NAMES.iter().map(|s| (*s).to_string()).collect();
        FeatureMatrix::new(data, n, num_cols, col_names)
    }
}

#[inline]
fn validate_report_len(actual: usize, expected: usize, context: &str) -> Result<()> {
    if actual != expected {
        return Err(AmlgraphError::DimensionMismatch {
            expected,
            actual,
            context: context.to_string(),
        });
    }
    Ok(())
}

fn resolve_feature_threads(requested: usize, num_vertices: usize) -> usize {
    if num_vertices < 2048 {
        return 1;
    }
    let avail = if requested == 0 {
        thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    } else {
        requested
    };
    avail.max(1).min(num_vertices / 512).max(1)
}

#[allow(clippy::too_many_arguments)]
fn fill_feature_rows(
    v_start: usize,
    v_end: usize,
    graph: &TransactionGraph,
    structuring: &StructuringReport,
    cycles: &CycleReport,
    layering: &LayeringReport,
    pagerank_scores: &[f64],
    ppr_scores: Option<&[f64]>,
    min_tx_for_benford: usize,
    out_data: &mut [f64],
) {
    let n = graph.num_vertices();
    let num_cols = AML_FEATURE_NAMES.len();
    let all_amounts = graph.all_amounts();
    let out_offsets = graph.out_offsets_slice();
    let out_edge_ids = graph.out_edge_ids_slice();
    let out_targets = graph.out_targets_slice();
    let in_offsets = graph.in_offsets_slice();
    let in_edge_ids = graph.in_edge_ids_slice();
    let in_sources = graph.in_sources_slice();
    let out_weights = graph.out_weights_slice();
    let in_weights = graph.in_weights_slice();

    // Lazily allocated O(V) epoch table touched only if a hub vertex has degree > SMALL_DEGREE_CP_LIMIT.
    let mut cp_epoch: Vec<u32> = Vec::new();
    let mut epoch = 0_u32;
    let mut small_cp_buf = [0_usize; SMALL_DEGREE_CP_LIMIT];

    for (local_idx, v) in (v_start..v_end).enumerate() {
        let o_start = out_offsets[v];
        let o_end = out_offsets[v + 1];
        let i_start = in_offsets[v];
        let i_end = in_offsets[v + 1];

        let out_eids = &out_edge_ids[o_start..o_end];
        let out_dsts = &out_targets[o_start..o_end];
        let in_eids = &in_edge_ids[i_start..i_end];
        let in_srcs = &in_sources[i_start..i_end];

        let d_out = out_eids.len();
        let d_in = in_eids.len();
        let d_tot = d_out + d_in;
        let s_out = out_weights[v];
        let s_in = in_weights[v];

        let distinct_cp = if d_tot == 0 {
            0
        } else if d_tot <= SMALL_DEGREE_CP_LIMIT {
            let mut k = 0_usize;
            for &dst in out_dsts {
                if !small_cp_buf[..k].contains(&dst) {
                    small_cp_buf[k] = dst;
                    k += 1;
                }
            }
            for &src in in_srcs {
                if !small_cp_buf[..k].contains(&src) {
                    small_cp_buf[k] = src;
                    k += 1;
                }
            }
            k
        } else {
            if cp_epoch.len() < n {
                cp_epoch.resize(n, 0);
            }
            if epoch == u32::MAX {
                cp_epoch.fill(0);
                epoch = 1;
            } else {
                epoch += 1;
            }
            let mut k = 0_usize;
            for &dst in out_dsts {
                if cp_epoch[dst] != epoch {
                    cp_epoch[dst] = epoch;
                    k += 1;
                }
            }
            for &src in in_srcs {
                if cp_epoch[src] != epoch {
                    cp_epoch[src] = epoch;
                    k += 1;
                }
            }
            k
        };

        let (mean_out, std_out) = if d_out == 0 {
            (0.0, 0.0)
        } else if d_out == 1 {
            (all_amounts[out_eids[0]], 0.0)
        } else {
            let mut out_stats = WelfordStats::new();
            for &eid in out_eids {
                out_stats.push_finite(all_amounts[eid]);
            }
            (
                out_stats.mean().unwrap_or(0.0),
                out_stats.std_sample().unwrap_or(0.0),
            )
        };

        let mean_in = if d_in > 0 { s_in / (d_in as f64) } else { 0.0 };

        let layering_count = layering.origin_counts[v]
            + layering.intermediary_counts[v]
            + layering.terminal_counts[v];

        let f15 = if let Some(ppr_slice) = ppr_scores {
            (1.0e-15 + ppr_slice[v]).log10()
        } else if d_tot >= min_tx_for_benford {
            first_digit_mad_from_edge_slices(out_eids, in_eids, all_amounts)
        } else {
            0.0
        };

        let row = &mut out_data[local_idx * num_cols..(local_idx + 1) * num_cols];
        row[0] = (d_out as f64).ln_1p();
        row[1] = (d_in as f64).ln_1p();
        row[2] = s_out.max(0.0).ln_1p();
        row[3] = s_in.max(0.0).ln_1p();
        row[4] = (s_out - s_in) / (s_out + s_in + 1.0e-12);
        row[5] = (distinct_cp as f64) / (d_tot.max(1) as f64);
        row[6] = mean_out.max(0.0).ln_1p();
        row[7] = std_out.max(0.0).ln_1p();
        row[8] = mean_in.max(0.0).ln_1p();
        row[9] = structuring.fan_in_edge_counts[v] as f64;
        row[10] = structuring.fan_out_edge_counts[v] as f64;
        row[11] = structuring.max_intensity_per_vertex[v];
        row[12] = (cycles.per_vertex_participation[v] as f64).ln_1p();
        row[13] = (layering_count as f64).ln_1p();
        row[14] = (1.0e-15 + pagerank_scores[v]).log10();
        row[15] = f15;
    }
}

/// Cache-friendly, thread-invariant row-major Welford z-score standardization ($ddof = 1$).
fn standardize_row_major_parallel(data: &mut [f64], n: usize, num_cols: usize, threads: usize) {
    let num_blocks = n.div_ceil(STANDARDIZE_BLOCK_ROWS);
    let block_elems = STANDARDIZE_BLOCK_ROWS * num_cols;
    let mut block_stats = vec![vec![WelfordStats::new(); num_cols]; num_blocks];

    if threads <= 1 || num_blocks <= 1 {
        for (chunk, stats) in data.chunks(block_elems).zip(block_stats.iter_mut()) {
            accumulate_block_welford(chunk, num_cols, stats);
        }
    } else {
        let blocks_per_thread = num_blocks.div_ceil(threads);
        let elems_per_thread = blocks_per_thread * block_elems;
        thread::scope(|scope| {
            for (data_part, stats_part) in data
                .chunks(elems_per_thread)
                .zip(block_stats.chunks_mut(blocks_per_thread))
            {
                scope.spawn(move || {
                    for (chunk, stats) in data_part.chunks(block_elems).zip(stats_part.iter_mut()) {
                        accumulate_block_welford(chunk, num_cols, stats);
                    }
                });
            }
        });
    }

    let mut global_stats = vec![WelfordStats::new(); num_cols];
    for bs in &block_stats {
        for j in 0..num_cols {
            global_stats[j].merge(bs[j]);
        }
    }

    let mut means = vec![0.0_f64; num_cols];
    let mut inv_stds = vec![0.0_f64; num_cols];
    for j in 0..num_cols {
        means[j] = global_stats[j].mean().unwrap_or(0.0);
        let std = global_stats[j].std_sample().unwrap_or(0.0);
        inv_stds[j] = if std > 0.0 { 1.0 / std } else { 0.0 };
    }

    if threads <= 1 || num_blocks <= 1 {
        scale_rows_4x(data, num_cols, &means, &inv_stds);
    } else {
        let rows_per_thread = n.div_ceil(threads);
        let elems_per_thread = rows_per_thread * num_cols;
        let means_ref = &means;
        let inv_ref = &inv_stds;
        thread::scope(|scope| {
            for data_part in data.chunks_mut(elems_per_thread) {
                scope.spawn(move || {
                    scale_rows_4x(data_part, num_cols, means_ref, inv_ref);
                });
            }
        });
    }
}

#[inline]
fn accumulate_block_welford(block: &[f64], num_cols: usize, stats: &mut [WelfordStats]) {
    for row in block.chunks_exact(num_cols) {
        for (s, &v) in stats.iter_mut().zip(row.iter()) {
            s.push_finite(v);
        }
    }
}

#[inline]
fn scale_rows_4x(data: &mut [f64], num_cols: usize, means: &[f64], inv_stds: &[f64]) {
    let (m_chunks, m_rem) = means.as_chunks::<4>();
    let (s_chunks, s_rem) = inv_stds.as_chunks::<4>();
    for row in data.chunks_exact_mut(num_cols) {
        let (r_chunks, r_rem) = row.as_chunks_mut::<4>();
        for ((rc, mc), sc) in r_chunks
            .iter_mut()
            .zip(m_chunks.iter())
            .zip(s_chunks.iter())
        {
            rc[0] = (rc[0] - mc[0]) * sc[0];
            rc[1] = (rc[1] - mc[1]) * sc[1];
            rc[2] = (rc[2] - mc[2]) * sc[2];
            rc[3] = (rc[3] - mc[3]) * sc[3];
        }
        for ((rv, &mv), &sv) in r_rem.iter_mut().zip(m_rem.iter()).zip(s_rem.iter()) {
            *rv = (*rv - mv) * sv;
        }
    }
}
