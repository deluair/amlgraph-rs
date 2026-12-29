//! Worked PhD Empirical Replication, Monte Carlo Size/Power Study & Policy Exercise
//! for `amlgraph-rs` (pure base Rust, zero external crates).
//!
//! Run with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Contents:
//! 1. **Part I-A (Monte Carlo Benford Forensics):** Finite-sample bias, RMSE, 95% Wald/t CI
//!    empirical coverage, size ($\delta = 0$), and power ($\delta > 0$) across sample sizes
//!    $N \in \{250, 1000, 5000, 20000\}$ and BSA sub-CTR structuring contamination rates
//!    $\delta \in \{0.000, 0.010, 0.025, 0.050\}$ ($R = 500$ replications per cell).
//! 2. **Part I-B (Monte Carlo Network AML Estimators):** Structuring hub recovery and
//!    intensity RMSE, temporal 3-cycle & 4-hop layering recall, PPR risk lift & Banach $L_1$
//!    error bound, and 16-feature Isolation Forest ROC-AUC across $V \in \{250, 1000, 4000\}$.
//! 3. **Part II (Worked Policy & Research Exercise):** BSA structuring threshold/window
//!    comparative statics (with legitimate corporate batch false-positive pressure), PPR
//!    damping/weighting sensitivity on unseeded illicit accounts, multi-signal surveillance
//!    fusion comparison, Benford forensic audit, and optional parity check on
//!    `benchmarks/data/parity.csv`.
//! 4. **Part III (LaTeX Output):** Three publication-ready `booktabs` + `threeparttable` tables.

#![forbid(unsafe_code)]

use std::path::Path;
use std::thread;
use std::time::Instant;

use amlgraph_core::io::read_transaction_graph_csv;
use amlgraph_core::linalg::{normal_inv_cdf, NeumaierSum, WelfordStats};
use amlgraph_core::rng::Xoshiro256PlusPlus;
use amlgraph_core::{
    AccountFeatureBuilder, AmlgraphError, BenfordAnalyzer, BenfordConfig, ConformityLevel,
    CycleConfig, CycleMode, DanglingPolicy, EdgeWeightMode, FeaturePipelineConfig,
    GraphBuildOptions, HarmonicMode, IForestConfig, IsolationForest, LayeringConfig, MotifDetector,
    PageRankConfig, PprSeed, PreparedPageRankGraph, Result, StructuringConfig, StructuringDetector,
    TransactionGraph, TransactionGraphBuilder,
};

const MASTER_SEED: u64 = 0x5048_445F_2026_0003;
const BASE_TIMESTAMP: i64 = 1_735_689_600; // 2025-01-01T00:00:00Z
const THIRTY_DAYS_SEC: i64 = 30 * 86_400;

const MC_BENFORD_NS: [usize; 4] = [250, 1_000, 5_000, 20_000];
const MC_BENFORD_DELTAS: [f64; 4] = [0.000, 0.010, 0.025, 0.050];
const MC_BENFORD_REPS: usize = 500;
const STRUCT_LOW: f64 = 8_500.0;
const STRUCT_HIGH: f64 = 9_999.0;

const MC_NET_VS: [usize; 3] = [250, 1_000, 4_000];
const MC_NET_REPS: usize = 80;
const MC_NET_BG_DEG_FACTOR: usize = 8;
const MC_NET_SYNDICATE_SIZE: usize = 13;

const POLICY_V: usize = 2_500;
const POLICY_BG_EDGES: usize = 24_500;
const POLICY_ILLICIT_COUNT: usize = 35;
const POLICY_UNSEEDED_COUNT: usize = 33;

/// Exact analytical population mean mantissa for $X \sim U(a, b)$ when $a, b \in [10^3, 10^4)$.
fn exact_structuring_mean_mantissa(a: f64, b: f64) -> f64 {
    let ln10 = 10.0_f64.ln();
    let integral_ln = (b * b.ln() - a * a.ln()) - (b - a);
    integral_ln / ((b - a) * ln10) - 3.0
}

/// Exact population probability $P(D_1 = 9)$ under mixture $(1-\delta)\text{Benford} + \delta U(a, b)$.
fn exact_p1_d9_target(delta: f64) -> f64 {
    let p_benford_d9 = (1.0_f64 + 1.0 / 9.0).log10();
    let p_struct_d9 = (STRUCT_HIGH - 9_000.0) / (STRUCT_HIGH - STRUCT_LOW);
    (1.0 - delta) * p_benford_d9 + delta * p_struct_d9
}

/// Exact population mean mantissa $\mathbb{E}[m(X)]$ under the mixture DGP.
fn exact_mean_mantissa_target(delta: f64) -> f64 {
    let mu_struct = exact_structuring_mean_mantissa(STRUCT_LOW, STRUCT_HIGH);
    (1.0 - delta) * 0.5 + delta * mu_struct
}

/// Exact structuring intensity formula matching `docs/MATH_SPEC.md`, Section 2.2.
fn analytical_structuring_intensity(
    amounts: &[f64],
    distinct_cp: usize,
    cfg: &StructuringConfig,
) -> f64 {
    let c = amounts.len() as f64;
    let k = distinct_cp as f64;
    let mut w_sum = NeumaierSum::new();
    let mut prox_sum = NeumaierSum::new();
    let band_width = cfg.max_amount - cfg.min_amount;
    for &amt in amounts {
        w_sum.add(amt);
        prox_sum.add((amt - cfg.min_amount) / band_width);
    }
    let total_w = w_sum.total();
    (total_w / cfg.ctr_threshold) * (0.5 + 0.5 * (prox_sum.total() / c)) * (k / c)
}

/// Exact Mann-Whitney U ROC-AUC with average-rank tie handling.
fn compute_roc_auc(scores: &[f64], labels: &[bool]) -> f64 {
    let n = scores.len();
    let mut n_pos = 0_usize;
    for &lbl in labels {
        if lbl {
            n_pos += 1;
        }
    }
    let n_neg = n - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return f64::NAN;
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]).then_with(|| a.cmp(&b)));

    let mut rank_sum_pos = NeumaierSum::new();
    let mut i = 0_usize;
    while i < n {
        let val = scores[order[i]];
        let mut j = i + 1;
        while j < n && scores[order[j]].total_cmp(&val).is_eq() {
            j += 1;
        }
        // 1-based average rank for ties spanning [i, j).
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        for &idx in &order[i..j] {
            if labels[idx] {
                rank_sum_pos.add(avg_rank);
            }
        }
        i = j;
    }

    let pos_f = n_pos as f64;
    let neg_f = n_neg as f64;
    (rank_sum_pos.total() - 0.5 * pos_f * (pos_f + 1.0)) / (pos_f * neg_f)
}

/// Exact tie-aware Average Precision (PR-AUC) across unique score thresholds.
fn compute_pr_auc(scores: &[f64], labels: &[bool]) -> f64 {
    let n = scores.len();
    let n_pos = labels.iter().filter(|&&l| l).count();
    if n_pos == 0 || n == 0 {
        return f64::NAN;
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));

    let mut ap = NeumaierSum::new();
    let mut tp = 0_usize;
    let mut seen = 0_usize;
    let mut i = 0_usize;
    while i < n {
        let val = scores[order[i]];
        let mut j = i + 1;
        while j < n && scores[order[j]].total_cmp(&val).is_eq() {
            j += 1;
        }
        let mut group_pos = 0_usize;
        for &idx in &order[i..j] {
            if labels[idx] {
                group_pos += 1;
            }
        }
        seen += j - i;
        if group_pos > 0 {
            tp += group_pos;
            let precision = (tp as f64) / (seen as f64);
            let recall_step = (group_pos as f64) / (n_pos as f64);
            ap.add(precision * recall_step);
        }
        i = j;
    }
    ap.total()
}

/// Precision and Recall among the top-`k` ranked indices `(score desc, index asc)`.
fn precision_recall_at_k(scores: &[f64], labels: &[bool], k: usize) -> (f64, f64) {
    let n = scores.len();
    let n_pos = labels.iter().filter(|&&l| l).count();
    if k == 0 || n == 0 || n_pos == 0 {
        return (0.0, 0.0);
    }
    let kk = k.min(n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    let mut hits = 0_usize;
    for &idx in &order[..kk] {
        if labels[idx] {
            hits += 1;
        }
    }
    ((hits as f64) / (kk as f64), (hits as f64) / (n_pos as f64))
}

fn default_num_threads() -> usize {
    thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(16)
}

fn f64_mean(sum: &NeumaierSum, n: usize) -> f64 {
    sum.total() / (n as f64)
}

fn f64_rmse(sq_err_sum: &NeumaierSum, n: usize) -> f64 {
    (sq_err_sum.total() / (n as f64)).sqrt()
}

/// Returns `(low, high)` empirical quantiles using linear interpolation (type 7).
fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

// ===========================================================================
// Part I-A: Monte Carlo Benford Forensics Size, Power, Bias, RMSE & Coverage
// ===========================================================================

#[derive(Debug, Clone, Copy)]
struct BenfordRepOutput {
    p1_d9: f64,
    ci_d9_covered: bool,
    mean_mantissa: f64,
    ci_m_covered: bool,
    reject_d1: bool,
    reject_d12: bool,
    reject_arc: bool,
    mad_d1: f64,
    mad_d12: f64,
    nonconform_d1: bool,
}

#[derive(Debug, Clone, Copy)]
struct BenfordCellSummary {
    n: usize,
    delta: f64,
    p1_d9_bias: f64,
    p1_d9_rmse: f64,
    p1_d9_cov95: f64,
    m_bias: f64,
    m_rmse: f64,
    m_cov95: f64,
    rej_d1_chi2: f64,
    rej_d12_chi2: f64,
    rej_arc: f64,
    mean_mad_d1: f64,
    mean_mad_d12: f64,
    nonconform_d1_rate: f64,
}

fn run_benford_mc_cell(
    cell_idx: usize,
    n: usize,
    delta: f64,
    z975: f64,
    threads: usize,
) -> Result<BenfordCellSummary> {
    let p1_d9_target = exact_p1_d9_target(delta);
    let m_target = exact_mean_mantissa_target(delta);
    let benford_cfg = BenfordConfig::default();

    let mut rep_outputs = vec![
        BenfordRepOutput {
            p1_d9: 0.0,
            ci_d9_covered: false,
            mean_mantissa: 0.0,
            ci_m_covered: false,
            reject_d1: false,
            reject_d12: false,
            reject_arc: false,
            mad_d1: 0.0,
            mad_d12: 0.0,
            nonconform_d1: false,
        };
        MC_BENFORD_REPS
    ];

    let workers = threads.clamp(1, MC_BENFORD_REPS);
    let chunk_size = MC_BENFORD_REPS.div_ceil(workers);

    thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(workers);
        for (chunk_idx, out_slice) in rep_outputs.chunks_mut(chunk_size).enumerate() {
            let start_rep = chunk_idx * chunk_size;
            handles.push(scope.spawn(move || -> Result<()> {
                let mut sample = Vec::with_capacity(n);
                for (offset, slot) in out_slice.iter_mut().enumerate() {
                    let rep = start_rep + offset;
                    let stream_id = 100_000_u64 + ((cell_idx as u64) * 10_000) + (rep as u64);
                    let mut rng = Xoshiro256PlusPlus::derive_stream(MASTER_SEED, stream_id);

                    sample.clear();
                    for _ in 0..n {
                        let x = if delta > 0.0 && rng.next_f64() < delta {
                            STRUCT_LOW + rng.next_f64() * (STRUCT_HIGH - STRUCT_LOW)
                        } else {
                            10.0_f64.powf(1.0 + 5.0 * rng.next_f64())
                        };
                        sample.push(x);
                    }

                    let report =
                        BenfordAnalyzer::analyze_suite_with_threads(&sample, &benford_cfg, 1)?;
                    let d9 = report.first_digit.digits[8];
                    let p_hat = d9.observed_prop;
                    let se_p = ((p_hat * (1.0 - p_hat)) / (n as f64)).sqrt();
                    let ci_d9_covered = (p_hat - z975 * se_p) <= p1_d9_target
                        && p1_d9_target <= (p_hat + z975 * se_p);

                    let m_hat = report.mantissa_arc.mean_mantissa;
                    let se_m = (report.mantissa_arc.variance_mantissa / (n as f64)).sqrt();
                    let ci_m_covered =
                        (m_hat - z975 * se_m) <= m_target && m_target <= (m_hat + z975 * se_m);

                    *slot = BenfordRepOutput {
                        p1_d9: p_hat,
                        ci_d9_covered,
                        mean_mantissa: m_hat,
                        ci_m_covered,
                        reject_d1: report.first_digit.chi2_pvalue < 0.05,
                        reject_d12: report.first_two_digits.chi2_pvalue < 0.05,
                        reject_arc: report.mantissa_arc.rayleigh_pvalue < 0.05,
                        mad_d1: report.first_digit.mad,
                        mad_d12: report.first_two_digits.mad,
                        nonconform_d1: report.first_digit.conformity
                            == ConformityLevel::Nonconformity,
                    };
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| AmlgraphError::IoError {
                context: "run_benford_mc_cell".to_string(),
                message: "worker thread terminated unexpectedly".to_string(),
            })??;
        }
        Ok(())
    })?;

    // Aggregate deterministically in ascending replication order.
    let mut d9_err = NeumaierSum::new();
    let mut d9_sq = NeumaierSum::new();
    let mut d9_cov = 0_usize;
    let mut m_err = NeumaierSum::new();
    let mut m_sq = NeumaierSum::new();
    let mut m_cov = 0_usize;
    let mut rej_d1 = 0_usize;
    let mut rej_d12 = 0_usize;
    let mut rej_arc = 0_usize;
    let mut mad1_sum = NeumaierSum::new();
    let mut mad12_sum = NeumaierSum::new();
    let mut nc1 = 0_usize;

    for r in &rep_outputs {
        let e_p = r.p1_d9 - p1_d9_target;
        d9_err.add(e_p);
        d9_sq.add(e_p * e_p);
        if r.ci_d9_covered {
            d9_cov += 1;
        }
        let e_m = r.mean_mantissa - m_target;
        m_err.add(e_m);
        m_sq.add(e_m * e_m);
        if r.ci_m_covered {
            m_cov += 1;
        }
        if r.reject_d1 {
            rej_d1 += 1;
        }
        if r.reject_d12 {
            rej_d12 += 1;
        }
        if r.reject_arc {
            rej_arc += 1;
        }
        mad1_sum.add(r.mad_d1);
        mad12_sum.add(r.mad_d12);
        if r.nonconform_d1 {
            nc1 += 1;
        }
    }

    let rf = MC_BENFORD_REPS as f64;
    Ok(BenfordCellSummary {
        n,
        delta,
        p1_d9_bias: f64_mean(&d9_err, MC_BENFORD_REPS),
        p1_d9_rmse: f64_rmse(&d9_sq, MC_BENFORD_REPS),
        p1_d9_cov95: (d9_cov as f64) / rf,
        m_bias: f64_mean(&m_err, MC_BENFORD_REPS),
        m_rmse: f64_rmse(&m_sq, MC_BENFORD_REPS),
        m_cov95: (m_cov as f64) / rf,
        rej_d1_chi2: (rej_d1 as f64) / rf,
        rej_d12_chi2: (rej_d12 as f64) / rf,
        rej_arc: (rej_arc as f64) / rf,
        mean_mad_d1: f64_mean(&mad1_sum, MC_BENFORD_REPS),
        mean_mad_d12: f64_mean(&mad12_sum, MC_BENFORD_REPS),
        nonconform_d1_rate: (nc1 as f64) / rf,
    })
}

fn verify_benford_mc_sanity(cells: &[BenfordCellSummary]) -> Result<()> {
    let mut prev_rmse = f64::INFINITY;
    for &n in &MC_BENFORD_NS {
        let cell = cells
            .iter()
            .find(|c| c.n == n && c.delta == 0.0)
            .ok_or_else(|| AmlgraphError::invalid_param("benford_mc", "missing H0 cell"))?;
        if cell.p1_d9_rmse >= prev_rmse {
            return Err(AmlgraphError::InvalidParameter {
                name: "benford_mc_rmse".to_string(),
                reason: format!(
                    "expected H0 p1(9) RMSE to decrease monotonically with N, got {:.6} >= {:.6} at N={n}",
                    cell.p1_d9_rmse, prev_rmse
                ),
            });
        }
        prev_rmse = cell.p1_d9_rmse;
    }

    let large_h0 = cells
        .iter()
        .find(|c| c.n == 20_000 && c.delta == 0.0)
        .ok_or_else(|| AmlgraphError::invalid_param("benford_mc", "missing N=20000 H0 cell"))?;
    if !(0.02..=0.09).contains(&large_h0.rej_d1_chi2) {
        return Err(AmlgraphError::InvalidParameter {
            name: "benford_mc_size".to_string(),
            reason: format!(
                "H0 D1 chi2 size {:.4} at N=20000 outside [0.02, 0.09]",
                large_h0.rej_d1_chi2
            ),
        });
    }
    if !(0.91..=0.99).contains(&large_h0.p1_d9_cov95) || !(0.91..=0.99).contains(&large_h0.m_cov95)
    {
        return Err(AmlgraphError::InvalidParameter {
            name: "benford_mc_coverage".to_string(),
            reason: format!(
                "H0 95% CI coverage out of [0.91, 0.99] at N=20000: d9={:.4}, mantissa={:.4}",
                large_h0.p1_d9_cov95, large_h0.m_cov95
            ),
        });
    }
    Ok(())
}

// ===========================================================================
// Part I-B: Monte Carlo Network AML Estimator Study Across Graph Scales
// ===========================================================================

#[derive(Debug, Clone, Copy)]
struct NetworkRepOutput {
    hub_detected: bool,
    bg_fp_rate: f64,
    intensity_hat: f64,
    intensity_err: f64,
    cycle_recalled: bool,
    layering_recalled: bool,
    ppr_risk_lift: f64,
    ppr_error_bound: f64,
    iforest_auc: f64,
    iforest_p13: f64,
    score_sep: f64,
}

#[derive(Debug, Clone, Copy)]
struct NetworkScaleSummary {
    num_vertices: usize,
    avg_edges: f64,
    hub_recall: f64,
    bg_fpr: f64,
    mean_intensity: f64,
    intensity_bias: f64,
    intensity_rmse: f64,
    cycle_recall: f64,
    layering_recall: f64,
    mean_ppr_lift: f64,
    max_ppr_bound: f64,
    auc_mean: f64,
    auc_sd: f64,
    auc_ci_lo: f64,
    auc_ci_hi: f64,
    p13_mean: f64,
    score_sep_mean: f64,
    elapsed_ms: f64,
}

fn build_mc_network_graph(
    num_vertices: usize,
    rng: &mut Xoshiro256PlusPlus,
    struct_cfg: &StructuringConfig,
) -> Result<(TransactionGraph, f64)> {
    let bg_edges = num_vertices * MC_NET_BG_DEG_FACTOR;
    let mut builder = TransactionGraphBuilder::with_capacity(
        num_vertices,
        bg_edges + 16,
        GraphBuildOptions {
            allow_self_loops: false,
            validate_positive_amounts: true,
        },
    );

    // Ensure all vertex IDs 0..num_vertices exist cleanly even if isolated.
    for v in 0..num_vertices {
        builder.intern_account(&format!("acct_{v}"));
    }

    // Background Benford-conforming log-uniform transactions over 30 days.
    for _ in 0..bg_edges {
        let src = rng.gen_range_usize(num_vertices)?;
        let mut dst = rng.gen_range_usize(num_vertices - 1)?;
        if dst >= src {
            dst += 1;
        }
        let amount = 10.0_f64.powf(1.5 + 3.5 * rng.next_f64());
        let ts = BASE_TIMESTAMP + (rng.gen_range_usize(THIRTY_DAYS_SEC as usize)? as i64);
        builder.add_indexed_transaction(src, dst, amount, ts)?;
    }

    // Planted criminal syndicate on disjoint vertices 0..13:
    // - Fan-in structuring hub v=0 with 4 distinct mules 1..=4 within 4 hours.
    let t_syn = BASE_TIMESTAMP + 10 * 86_400;
    let mut planted_struct_amounts = [0.0_f64; 4];
    for (idx, mule) in (1_usize..=4_usize).enumerate() {
        let amt = 8_900.0 + rng.next_f64() * 1_050.0;
        planted_struct_amounts[idx] = amt;
        let ts = t_syn + (idx as i64) * 3_600;
        builder.add_indexed_transaction(mule, 0, amt, ts)?;
    }
    let true_intensity = analytical_structuring_intensity(&planted_struct_amounts, 4, struct_cfg);

    // - Bridge from structuring hub v=0 -> wash-trading cycle 5 -> 6 -> 7 -> 5.
    builder.add_indexed_transaction(0, 5, 35_000.0, t_syn + 18_000)?;
    builder.add_indexed_transaction(5, 6, 42_000.0, t_syn + 21_600)?;
    builder.add_indexed_transaction(6, 7, 42_000.0 * 0.96, t_syn + 25_200)?;
    builder.add_indexed_transaction(7, 5, 42_000.0 * 0.96 * 0.96, t_syn + 28_800)?;

    // - Bridge from cycle node 7 -> 4-hop layering chain 8 -> 9 -> 10 -> 11 -> 12.
    //   Ratio 65000 / 38000 = 1.71 > 1.02 avoids merging bridge into the 4-hop chain.
    builder.add_indexed_transaction(7, 8, 38_000.0, t_syn + 30_000)?;
    let mut lay_amt = 65_000.0_f64;
    for hop in 0_usize..4_usize {
        builder.add_indexed_transaction(
            8 + hop,
            9 + hop,
            lay_amt,
            t_syn + 36_000 + (hop as i64) * 7_200,
        )?;
        lay_amt *= 0.95;
    }

    Ok((builder.build()?, true_intensity))
}

fn run_network_mc_scale(
    scale_idx: usize,
    num_vertices: usize,
    threads: usize,
) -> Result<NetworkScaleSummary> {
    let t0 = Instant::now();
    let struct_cfg = StructuringConfig::default();
    let cycle_cfg = CycleConfig {
        mode: CycleMode::TemporalFlow,
        min_length: 3,
        max_length: 3,
        max_window_seconds: Some(86_400),
        min_amount: 10_000.0,
        min_retention_ratio: 0.80,
        max_retention_ratio: 1.05,
        max_cycles: Some(10_000),
    };
    let layering_cfg = LayeringConfig {
        min_hops: 4,
        max_hops: 4,
        min_initial_amount: 10_000.0,
        max_hop_delay_seconds: 86_400,
        max_total_duration_seconds: 604_800,
        min_hop_retention: 0.85,
        max_hop_retention: 1.02,
        min_cumulative_retention: 0.50,
        max_cumulative_retention: 1.10,
        max_chains: Some(10_000),
    };
    let pr_cfg = PageRankConfig {
        damping: 0.85,
        tolerance: 1.0e-12,
        max_iterations: 500,
        weight_mode: EdgeWeightMode::AmountWeighted,
        dangling_policy: DanglingPolicy::Personalization,
        num_threads: 1,
    };
    let feat_cfg = FeaturePipelineConfig {
        standardize: false,
        min_tx_for_benford: 20,
        structuring: struct_cfg,
        cycles: cycle_cfg,
        layering: layering_cfg,
        pagerank: pr_cfg,
    };

    let mut rep_outputs = vec![
        NetworkRepOutput {
            hub_detected: false,
            bg_fp_rate: 0.0,
            intensity_hat: 0.0,
            intensity_err: 0.0,
            cycle_recalled: false,
            layering_recalled: false,
            ppr_risk_lift: 0.0,
            ppr_error_bound: 0.0,
            iforest_auc: 0.0,
            iforest_p13: 0.0,
            score_sep: 0.0,
        };
        MC_NET_REPS
    ];
    let mut edge_counts = vec![0_usize; MC_NET_REPS];

    let workers = threads.clamp(1, MC_NET_REPS);
    let chunk_size = MC_NET_REPS.div_ceil(workers);

    let feat_cfg_ref = &feat_cfg;
    thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(workers);
        for (chunk_idx, (out_slice, e_slice)) in rep_outputs
            .chunks_mut(chunk_size)
            .zip(edge_counts.chunks_mut(chunk_size))
            .enumerate()
        {
            let start_rep = chunk_idx * chunk_size;
            handles.push(scope.spawn(move || -> Result<()> {
                let mut labels = vec![false; num_vertices];
                for slot in labels.iter_mut().take(MC_NET_SYNDICATE_SIZE) {
                    *slot = true;
                }
                let seeds = [PprSeed {
                    vertex: 0,
                    weight: 1.0,
                }];

                for (offset, (slot, e_slot)) in
                    out_slice.iter_mut().zip(e_slice.iter_mut()).enumerate()
                {
                    let rep = start_rep + offset;
                    let stream_id = 500_000_u64 + ((scale_idx as u64) * 1_000) + (rep as u64);
                    let mut rng = Xoshiro256PlusPlus::derive_stream(MASTER_SEED, stream_id);

                    let (graph, true_intensity) =
                        build_mc_network_graph(num_vertices, &mut rng, &struct_cfg)?;
                    *e_slot = graph.num_edges();

                    let structuring =
                        StructuringDetector::detect_with_threads(&graph, &struct_cfg, 1)?;
                    let hub_alert = structuring.fan_in_alerts.iter().find(|a| a.vertex == 0);
                    let hub_detected = hub_alert.is_some();
                    let intensity_hat = hub_alert.map_or(0.0, |a| a.intensity_score);

                    let mut bg_alert_vertices = vec![false; num_vertices];
                    for a in &structuring.fan_in_alerts {
                        if a.vertex >= MC_NET_SYNDICATE_SIZE {
                            bg_alert_vertices[a.vertex] = true;
                        }
                    }
                    for a in &structuring.fan_out_alerts {
                        if a.vertex >= MC_NET_SYNDICATE_SIZE {
                            bg_alert_vertices[a.vertex] = true;
                        }
                    }
                    let bg_fp_count = bg_alert_vertices.iter().filter(|&&b| b).count();
                    let bg_fp_rate =
                        (bg_fp_count as f64) / ((num_vertices - MC_NET_SYNDICATE_SIZE) as f64);

                    let cycles = MotifDetector::detect_cycles_with_threads(&graph, &cycle_cfg, 1)?;
                    let cycle_recalled = cycles.cycles.iter().any(|c| {
                        c.vertices.len() == 3
                            && c.vertices.contains(&5)
                            && c.vertices.contains(&6)
                            && c.vertices.contains(&7)
                    });

                    let layering = MotifDetector::detect_layering_chains_with_threads(
                        &graph,
                        &layering_cfg,
                        1,
                    )?;
                    let layering_recalled = layering
                        .chains
                        .iter()
                        .any(|ch| ch.vertices == [8, 9, 10, 11, 12]);

                    let prepared = PreparedPageRankGraph::prepare(&graph, pr_cfg.weight_mode, 1)?;
                    let pr = prepared.pagerank(&pr_cfg)?;
                    let ppr = prepared.personalized_pagerank(&seeds, &pr_cfg)?;

                    let mut syn_ppr = NeumaierSum::new();
                    let mut bg_ppr = NeumaierSum::new();
                    for (v, &score) in ppr.scores.iter().enumerate() {
                        if (1..MC_NET_SYNDICATE_SIZE).contains(&v) {
                            syn_ppr.add(score);
                        } else if v >= MC_NET_SYNDICATE_SIZE {
                            bg_ppr.add(score);
                        }
                    }
                    let mean_syn_ppr = syn_ppr.total() / ((MC_NET_SYNDICATE_SIZE - 1) as f64);
                    let mean_bg_ppr =
                        bg_ppr.total() / ((num_vertices - MC_NET_SYNDICATE_SIZE) as f64);
                    let ppr_risk_lift = mean_syn_ppr / mean_bg_ppr.max(1.0e-18);

                    let features = AccountFeatureBuilder::build_feature_matrix_from_reports(
                        &graph,
                        &structuring,
                        &cycles,
                        &layering,
                        &pr,
                        Some(&ppr),
                        feat_cfg_ref,
                    )?;
                    let if_cfg = IForestConfig {
                        num_trees: 100,
                        subsample_size: 256,
                        max_depth: None,
                        seed: MASTER_SEED ^ stream_id,
                        harmonic_mode: HarmonicMode::EulerMascheroni,
                        contamination: None,
                        score_threshold: 0.60,
                        num_threads: 1,
                    };
                    let forest = IsolationForest::fit(&features, if_cfg)?;
                    let anom = forest.score_matrix(&features)?;

                    let iforest_auc = compute_roc_auc(&anom.scores, &labels);
                    let (iforest_p13, _) =
                        precision_recall_at_k(&anom.scores, &labels, MC_NET_SYNDICATE_SIZE);
                    let mut syn_s = NeumaierSum::new();
                    let mut bg_s = NeumaierSum::new();
                    for (v, &s) in anom.scores.iter().enumerate() {
                        if v < MC_NET_SYNDICATE_SIZE {
                            syn_s.add(s);
                        } else {
                            bg_s.add(s);
                        }
                    }
                    let score_sep = (syn_s.total() / (MC_NET_SYNDICATE_SIZE as f64))
                        - (bg_s.total() / ((num_vertices - MC_NET_SYNDICATE_SIZE) as f64));

                    *slot = NetworkRepOutput {
                        hub_detected,
                        bg_fp_rate,
                        intensity_hat,
                        intensity_err: intensity_hat - true_intensity,
                        cycle_recalled,
                        layering_recalled,
                        ppr_risk_lift,
                        ppr_error_bound: ppr.error_bound_l1,
                        iforest_auc,
                        iforest_p13,
                        score_sep,
                    };
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| AmlgraphError::IoError {
                context: "run_network_mc_scale".to_string(),
                message: "worker thread terminated unexpectedly".to_string(),
            })??;
        }
        Ok(())
    })?;

    let mut e_sum = NeumaierSum::new();
    for &ec in &edge_counts {
        e_sum.add(ec as f64);
    }
    let mut hub_hits = 0_usize;
    let mut cyc_hits = 0_usize;
    let mut lay_hits = 0_usize;
    let mut fpr_sum = NeumaierSum::new();
    let mut int_sum = NeumaierSum::new();
    let mut int_err = NeumaierSum::new();
    let mut int_sq = NeumaierSum::new();
    let mut lift_sum = NeumaierSum::new();
    let mut max_bound = 0.0_f64;
    let mut auc_stats = WelfordStats::new();
    let mut auc_vals = Vec::with_capacity(MC_NET_REPS);
    let mut p13_sum = NeumaierSum::new();
    let mut sep_sum = NeumaierSum::new();

    for r in &rep_outputs {
        if r.hub_detected {
            hub_hits += 1;
        }
        if r.cycle_recalled {
            cyc_hits += 1;
        }
        if r.layering_recalled {
            lay_hits += 1;
        }
        fpr_sum.add(r.bg_fp_rate);
        int_sum.add(r.intensity_hat);
        int_err.add(r.intensity_err);
        int_sq.add(r.intensity_err * r.intensity_err);
        lift_sum.add(r.ppr_risk_lift);
        if r.ppr_error_bound > max_bound {
            max_bound = r.ppr_error_bound;
        }
        auc_stats.push(r.iforest_auc)?;
        auc_vals.push(r.iforest_auc);
        p13_sum.add(r.iforest_p13);
        sep_sum.add(r.score_sep);
    }
    auc_vals.sort_by(f64::total_cmp);

    let rf = MC_NET_REPS as f64;
    Ok(NetworkScaleSummary {
        num_vertices,
        avg_edges: f64_mean(&e_sum, MC_NET_REPS),
        hub_recall: (hub_hits as f64) / rf,
        bg_fpr: f64_mean(&fpr_sum, MC_NET_REPS),
        mean_intensity: f64_mean(&int_sum, MC_NET_REPS),
        intensity_bias: f64_mean(&int_err, MC_NET_REPS),
        intensity_rmse: f64_rmse(&int_sq, MC_NET_REPS),
        cycle_recall: (cyc_hits as f64) / rf,
        layering_recall: (lay_hits as f64) / rf,
        mean_ppr_lift: f64_mean(&lift_sum, MC_NET_REPS),
        max_ppr_bound: max_bound,
        auc_mean: auc_stats.mean().unwrap_or(f64::NAN),
        auc_sd: auc_stats.std_sample().unwrap_or(0.0),
        auc_ci_lo: quantile_sorted(&auc_vals, 0.025),
        auc_ci_hi: quantile_sorted(&auc_vals, 0.975),
        p13_mean: f64_mean(&p13_sum, MC_NET_REPS),
        score_sep_mean: f64_mean(&sep_sum, MC_NET_REPS),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1_000.0,
    })
}

// ===========================================================================
// Part II: Worked Empirical-Style Policy & Surveillance Fusion Exercise
// ===========================================================================

struct PolicyLedger {
    graph: TransactionGraph,
    illicit_labels: Vec<bool>,
    unseeded_eval_mask: Vec<bool>,
    true_hub_labels: Vec<bool>,
    confirmed_seeds: Vec<PprSeed>,
}

fn build_policy_ledger() -> Result<PolicyLedger> {
    let mut rng = Xoshiro256PlusPlus::derive_stream(MASTER_SEED, 999_001);
    let mut builder = TransactionGraphBuilder::with_capacity(
        POLICY_V,
        POLICY_BG_EDGES + 200,
        GraphBuildOptions {
            allow_self_loops: false,
            validate_positive_amounts: true,
        },
    );

    for v in 0..POLICY_V {
        builder.intern_account(&format!("acct_{v:04}"));
    }

    // 1. Background economy across 4 tiers: retail, SME, corporate, correspondent.
    //    Keep background accounts in [35, POLICY_V) so illicit indices 0..35 are disjoint.
    let bg_start = POLICY_ILLICIT_COUNT;
    let bg_span = POLICY_V - bg_start;
    for _ in 0..POLICY_BG_EDGES {
        let src = bg_start + rng.gen_range_usize(bg_span)?;
        let mut dst = bg_start + rng.gen_range_usize(bg_span - 1)?;
        if dst >= src {
            dst += 1;
        }
        let tier = rng.next_f64();
        let amount = if tier < 0.55 {
            // Retail scale mixture
            10.0_f64.powf(1.2 + 2.3 * rng.next_f64())
        } else if tier < 0.85 {
            // SME scale mixture
            10.0_f64.powf(2.0 + 2.6 * rng.next_f64())
        } else {
            // Corporate / correspondent scale mixture
            10.0_f64.powf(3.0 + 2.6 * rng.next_f64())
        };
        let ts = BASE_TIMESTAMP + (rng.gen_range_usize(THIRTY_DAYS_SEC as usize)? as i64);
        builder.add_indexed_transaction(src, dst, amount, ts)?;
    }

    // 2. Realistic compliance false-positive pressure: 15 legitimate corporate recurring
    //    vendor batch hubs in [$8,100, $8,700] (below $9,000, inside default [$8k, $10k) band).
    for b in 0_usize..15_usize {
        let corp_hub = 100 + b * 20;
        let t_batch = BASE_TIMESTAMP + ((b as i64) + 2) * 86_400;
        for j in 0_usize..4_usize {
            let vendor = corp_hub + 1 + j;
            let amt = 8_100.0 + rng.next_f64() * 600.0;
            let ts = t_batch + (j as i64) * 14_400;
            if b % 2 == 0 {
                builder.add_indexed_transaction(vendor, corp_hub, amt, ts)?;
            } else {
                builder.add_indexed_transaction(corp_hub, vendor, amt, ts)?;
            }
        }
    }

    // 3. Planted illicit network: exactly 35 distinct accounts (0..35).
    //    - Fan-in smurfing hubs: 0, 5, 10 (mules 1..4, 6..9, 11..14)
    //    - Fan-out disbursement hubs: 15, 20 (mules 16..19, 21..24)
    //    - Wash-trading & layering syndicate nodes: 25..34
    let mut illicit_labels = vec![false; POLICY_V];
    for lbl in illicit_labels.iter_mut().take(POLICY_ILLICIT_COUNT) {
        *lbl = true;
    }
    let mut true_hub_labels = vec![false; POLICY_V];
    for &h in &[0_usize, 5, 10, 15, 20] {
        true_hub_labels[h] = true;
    }

    // Fan-in hub 0 (confirmed SAR seed #1): 4 distinct mules in [$9,200, $9,950] over 12h.
    let t1 = BASE_TIMESTAMP + 5 * 86_400;
    for (j, mule) in (1_usize..=4_usize).enumerate() {
        builder.add_indexed_transaction(
            mule,
            0,
            9_200.0 + (j as f64) * 210.0,
            t1 + (j as i64) * 10_800,
        )?;
    }
    // Fan-in hub 5: 5 transfers from 4 distinct mules in [$9,150, $9,940] over 16h.
    let t2 = BASE_TIMESTAMP + 9 * 86_400;
    for (j, mule) in [6_usize, 7, 8, 9, 6].into_iter().enumerate() {
        builder.add_indexed_transaction(
            mule,
            5,
            9_150.0 + (j as f64) * 185.0,
            t2 + (j as i64) * 11_000,
        )?;
    }
    // Fan-in hub 10: 4 distinct mules in [$9,250, $9,910] over 15h.
    let t3 = BASE_TIMESTAMP + 13 * 86_400;
    for (j, mule) in (11_usize..=14_usize).enumerate() {
        builder.add_indexed_transaction(
            mule,
            10,
            9_250.0 + (j as f64) * 200.0,
            t3 + (j as i64) * 12_000,
        )?;
    }

    // Fan-out hub 15 (confirmed SAR seed #2): 4 distinct mules in [$9,100, $9,880] over 10h.
    let t4 = BASE_TIMESTAMP + 7 * 86_400;
    for (j, mule) in (16_usize..=19_usize).enumerate() {
        builder.add_indexed_transaction(
            15,
            mule,
            9_100.0 + (j as f64) * 230.0,
            t4 + (j as i64) * 9_000,
        )?;
    }
    // Fan-out hub 20: 4 distinct mules in [$9,120, $9,900] over 10h.
    let t5 = BASE_TIMESTAMP + 16 * 86_400;
    for (j, mule) in (21_usize..=24_usize).enumerate() {
        builder.add_indexed_transaction(
            20,
            mule,
            9_120.0 + (j as f64) * 240.0,
            t5 + (j as i64) * 9_000,
        )?;
    }

    // Cross-syndicate integration links enabling PPR risk propagation from seeds {0, 15}.
    builder.add_indexed_transaction(0, 5, 36_000.0, t1 + 50_000)?;
    builder.add_indexed_transaction(0, 25, 48_000.0, t1 + 54_000)?;
    builder.add_indexed_transaction(5, 10, 42_000.0, t2 + 60_000)?;
    builder.add_indexed_transaction(15, 20, 39_000.0, t4 + 45_000)?;
    builder.add_indexed_transaction(15, 28, 55_000.0, t4 + 50_000)?;
    builder.add_indexed_transaction(10, 31, 62_000.0, t3 + 55_000)?;
    builder.add_indexed_transaction(20, 32, 51_000.0, t5 + 48_000)?;

    // 4 temporal wash-trading cycles (L in {3, 4}, retention 0.94..0.98).
    let tc = BASE_TIMESTAMP + 18 * 86_400;
    // Cycle 1 (3-cycle): 25 -> 26 -> 27 -> 25
    builder.add_indexed_transaction(25, 26, 48_000.0, tc)?;
    builder.add_indexed_transaction(26, 27, 46_080.0, tc + 3_600)?;
    builder.add_indexed_transaction(27, 25, 44_236.8, tc + 7_200)?;
    // Cycle 2 (3-cycle): 28 -> 29 -> 30 -> 28
    builder.add_indexed_transaction(28, 29, 60_000.0, tc + 14_400)?;
    builder.add_indexed_transaction(29, 30, 58_200.0, tc + 18_000)?;
    builder.add_indexed_transaction(30, 28, 56_454.0, tc + 21_600)?;
    // Cycle 3 (4-cycle): 31 -> 32 -> 33 -> 34 -> 31
    builder.add_indexed_transaction(31, 32, 75_000.0, tc + 28_800)?;
    builder.add_indexed_transaction(32, 33, 72_000.0, tc + 32_400)?;
    builder.add_indexed_transaction(33, 34, 69_120.0, tc + 36_000)?;
    builder.add_indexed_transaction(34, 31, 66_355.2, tc + 39_600)?;
    // Cycle 4 (3-cycle): 25 -> 28 -> 31 -> 25
    builder.add_indexed_transaction(25, 28, 34_000.0, tc + 46_800)?;
    builder.add_indexed_transaction(28, 31, 32_980.0, tc + 50_400)?;
    builder.add_indexed_transaction(31, 25, 31_990.6, tc + 54_000)?;

    // 3 rapid 4-hop layering chains ($50k-$120k, retention 0.94..0.96).
    let tl = BASE_TIMESTAMP + 22 * 86_400;
    let chain1 = [25_usize, 26, 29, 32, 34];
    let mut a1 = 80_000.0;
    for h in 0..4 {
        builder.add_indexed_transaction(chain1[h], chain1[h + 1], a1, tl + (h as i64) * 5_400)?;
        a1 *= 0.95;
    }
    let chain2 = [27_usize, 30, 31, 33, 28];
    let mut a2 = 110_000.0;
    for h in 0..4 {
        builder.add_indexed_transaction(
            chain2[h],
            chain2[h + 1],
            a2,
            tl + 30_000 + (h as i64) * 5_400,
        )?;
        a2 *= 0.94;
    }
    let chain3 = [26_usize, 28, 32, 30, 34];
    let mut a3 = 56_000.0;
    for h in 0..4 {
        builder.add_indexed_transaction(
            chain3[h],
            chain3[h + 1],
            a3,
            tl + 60_000 + (h as i64) * 5_400,
        )?;
        a3 *= 0.96;
    }

    // Confirmed SAR seeds = {0, 15}; exclude them when evaluating out-of-sample discovery.
    let confirmed_seeds = vec![
        PprSeed {
            vertex: 0,
            weight: 1.0,
        },
        PprSeed {
            vertex: 15,
            weight: 1.0,
        },
    ];
    let mut unseeded_eval_mask = vec![true; POLICY_V];
    unseeded_eval_mask[0] = false;
    unseeded_eval_mask[15] = false;

    Ok(PolicyLedger {
        graph: builder.build()?,
        illicit_labels,
        unseeded_eval_mask,
        true_hub_labels,
        confirmed_seeds,
    })
}

fn filter_eval(scores: &[f64], labels: &[bool], mask: &[bool]) -> (Vec<f64>, Vec<bool>) {
    let mut s_out = Vec::with_capacity(scores.len());
    let mut l_out = Vec::with_capacity(labels.len());
    for i in 0..scores.len() {
        if mask[i] {
            s_out.push(scores[i]);
            l_out.push(labels[i]);
        }
    }
    (s_out, l_out)
}

#[derive(Debug, Clone)]
struct PolicyRegimeRow {
    label: &'static str,
    latex_label: &'static str,
    band_str: &'static str,
    window_str: &'static str,
    min_tx: usize,
    min_cp: usize,
    total_alerts: usize,
    true_hubs: usize,
    false_pos: usize,
    precision: f64,
    recall: f64,
    f1: f64,
    elapsed_ms: f64,
}

#[derive(Debug, Clone)]
struct FusionModelRow {
    label: &'static str,
    latex_label: &'static str,
    auc_all: f64,
    ap_all: f64,
    recall_at_35: f64,
    precision_at_35: f64,
    auc_unseeded: f64,
    ap_unseeded: f64,
    elapsed_ms: f64,
}

#[derive(Debug, Clone)]
struct PprSensRow {
    weight_label: &'static str,
    damping: f64,
    iters: usize,
    banach_bound: f64,
    auc_unseeded: f64,
    ap_unseeded: f64,
    recall_at_35_unseeded: f64,
}

struct PolicyExerciseReport {
    regime_rows: Vec<PolicyRegimeRow>,
    ppr_sens_rows: Vec<PprSensRow>,
    fusion_rows: Vec<FusionModelRow>,
    benford_rep: amlgraph_core::BenfordSuiteReport,
    num_vertices: usize,
    num_edges: usize,
}

fn run_policy_exercise(threads: usize) -> Result<PolicyExerciseReport> {
    let ledger = build_policy_ledger()?;
    let n_v = ledger.graph.num_vertices();
    let n_e = ledger.graph.num_edges();
    let n_true_hubs = ledger.true_hub_labels.iter().filter(|&&b| b).count();

    // 1. BSA structuring threshold/window comparative statics.
    let regimes: [(&str, &str, &str, &str, StructuringConfig); 5] = [
        (
            "A: Wide 72h",
            "Regime A: Wide 72h",
            "[\\$7k, \\$10k)",
            "72h",
            StructuringConfig {
                min_amount: 7_000.0,
                max_amount: 10_000.0,
                window_seconds: 72 * 3_600,
                min_tx_count: 3,
                min_distinct_counterparties: 2,
                min_aggregate_amount: 10_000.0,
                ctr_threshold: 10_000.0,
            },
        ),
        (
            "B: Baseline 24h",
            "Regime B: Baseline 24h",
            "[\\$8k, \\$10k)",
            "24h",
            StructuringConfig::default(),
        ),
        (
            "C: Baseline 72h",
            "Regime C: Baseline 72h",
            "[\\$8k, \\$10k)",
            "72h",
            StructuringConfig {
                window_seconds: 72 * 3_600,
                ..StructuringConfig::default()
            },
        ),
        (
            "D: Tight 24h",
            "Regime D: Tight 24h",
            "[\\$9k, \\$10k)",
            "24h",
            StructuringConfig {
                min_amount: 9_000.0,
                ..StructuringConfig::default()
            },
        ),
        (
            "E: Tight+HiFreq",
            "Regime E: Tight+HiFreq",
            "[\\$9k, \\$10k)",
            "24h",
            StructuringConfig {
                min_amount: 9_000.0,
                min_tx_count: 4,
                min_distinct_counterparties: 3,
                ..StructuringConfig::default()
            },
        ),
    ];

    let mut regime_rows = Vec::with_capacity(regimes.len());
    for (label, latex_label, band_str, window_str, cfg) in regimes {
        let ts = Instant::now();
        let rep = StructuringDetector::detect_with_threads(&ledger.graph, &cfg, threads)?;
        let elapsed_ms = ts.elapsed().as_secs_f64() * 1_000.0;

        let mut alerted = vec![false; n_v];
        for a in &rep.fan_in_alerts {
            alerted[a.vertex] = true;
        }
        for a in &rep.fan_out_alerts {
            alerted[a.vertex] = true;
        }
        let mut total_alerts = 0_usize;
        let mut true_hubs = 0_usize;
        let mut false_pos = 0_usize;
        for v in 0..n_v {
            if alerted[v] {
                total_alerts += 1;
                if ledger.true_hub_labels[v] {
                    true_hubs += 1;
                } else {
                    false_pos += 1;
                }
            }
        }
        let precision = if total_alerts > 0 {
            (true_hubs as f64) / (total_alerts as f64)
        } else {
            0.0
        };
        let recall = (true_hubs as f64) / (n_true_hubs as f64);
        let f1 = if precision + recall > 0.0 {
            2.0 * precision * recall / (precision + recall)
        } else {
            0.0
        };
        regime_rows.push(PolicyRegimeRow {
            label,
            latex_label,
            band_str,
            window_str,
            min_tx: cfg.min_tx_count,
            min_cp: cfg.min_distinct_counterparties,
            total_alerts,
            true_hubs,
            false_pos,
            precision,
            recall,
            f1,
            elapsed_ms,
        });
    }

    // 2. PPR damping and edge-weighting sensitivity (evaluating 33 unseeded illicit accounts).
    let mut ppr_sens_rows = Vec::with_capacity(8);
    for (weight_mode, weight_label) in [
        (EdgeWeightMode::AmountWeighted, "AmountWeighted"),
        (EdgeWeightMode::UnweightedSimple, "UnweightedSimple"),
    ] {
        let prepared = PreparedPageRankGraph::prepare(&ledger.graph, weight_mode, threads)?;
        for damping in [0.50_f64, 0.75, 0.85, 0.95] {
            let cfg = PageRankConfig {
                damping,
                tolerance: 1.0e-12,
                max_iterations: 500,
                weight_mode,
                dangling_policy: DanglingPolicy::Personalization,
                num_threads: threads,
            };
            let ppr = prepared.personalized_pagerank(&ledger.confirmed_seeds, &cfg)?;
            let (s_u, l_u) = filter_eval(
                &ppr.scores,
                &ledger.illicit_labels,
                &ledger.unseeded_eval_mask,
            );
            let auc_u = compute_roc_auc(&s_u, &l_u);
            let ap_u = compute_pr_auc(&s_u, &l_u);
            let (_, rec35_u) = precision_recall_at_k(&s_u, &l_u, 35);
            ppr_sens_rows.push(PprSensRow {
                weight_label,
                damping,
                iters: ppr.iterations,
                banach_bound: ppr.error_bound_l1,
                auc_unseeded: auc_u,
                ap_unseeded: ap_u,
                recall_at_35_unseeded: rec35_u,
            });
        }
    }

    // 3. Multi-signal surveillance fusion comparison on the policy ledger.
    let base_struct_cfg = StructuringConfig::default();
    let cycle_cfg = CycleConfig {
        mode: CycleMode::TemporalFlow,
        min_length: 3,
        max_length: 4,
        max_window_seconds: Some(86_400),
        min_amount: 10_000.0,
        min_retention_ratio: 0.80,
        max_retention_ratio: 1.05,
        max_cycles: Some(50_000),
    };
    let layering_cfg = LayeringConfig {
        min_hops: 4,
        max_hops: 4,
        max_chains: Some(50_000),
        ..LayeringConfig::default()
    };
    let pr_cfg = PageRankConfig {
        damping: 0.85,
        tolerance: 1.0e-12,
        max_iterations: 500,
        weight_mode: EdgeWeightMode::AmountWeighted,
        dangling_policy: DanglingPolicy::Personalization,
        num_threads: threads,
    };

    let t_s = Instant::now();
    let struct_rep =
        StructuringDetector::detect_with_threads(&ledger.graph, &base_struct_cfg, threads)?;
    let ms_struct = t_s.elapsed().as_secs_f64() * 1_000.0;

    let t_m = Instant::now();
    let cyc_rep = MotifDetector::detect_cycles_with_threads(&ledger.graph, &cycle_cfg, threads)?;
    let lay_rep =
        MotifDetector::detect_layering_chains_with_threads(&ledger.graph, &layering_cfg, threads)?;
    let ms_motifs = t_m.elapsed().as_secs_f64() * 1_000.0;

    let t_pr = Instant::now();
    let prepared_amt =
        PreparedPageRankGraph::prepare(&ledger.graph, EdgeWeightMode::AmountWeighted, threads)?;
    let pr_res = prepared_amt.pagerank(&pr_cfg)?;
    let ms_pr = t_pr.elapsed().as_secs_f64() * 1_000.0;

    let t_ppr = Instant::now();
    let ppr_res = prepared_amt.personalized_pagerank(&ledger.confirmed_seeds, &pr_cfg)?;
    let ms_ppr = t_ppr.elapsed().as_secs_f64() * 1_000.0;

    let eval_fusion = |label: &'static str,
                       latex_label: &'static str,
                       scores: &[f64],
                       elapsed_ms: f64|
     -> FusionModelRow {
        let auc_all = compute_roc_auc(scores, &ledger.illicit_labels);
        let ap_all = compute_pr_auc(scores, &ledger.illicit_labels);
        let (p35, r35) =
            precision_recall_at_k(scores, &ledger.illicit_labels, POLICY_ILLICIT_COUNT);
        let (s_u, l_u) = filter_eval(scores, &ledger.illicit_labels, &ledger.unseeded_eval_mask);
        let auc_unseeded = compute_roc_auc(&s_u, &l_u);
        let ap_unseeded = compute_pr_auc(&s_u, &l_u);
        FusionModelRow {
            label,
            latex_label,
            auc_all,
            ap_all,
            recall_at_35: r35,
            precision_at_35: p35,
            auc_unseeded,
            ap_unseeded,
            elapsed_ms,
        }
    };

    let mut fusion_rows = Vec::with_capacity(5);
    fusion_rows.push(eval_fusion(
        "M1: Structuring intensity",
        "M1: Structuring $\\sigma(S)$ only",
        &struct_rep.max_intensity_per_vertex,
        ms_struct,
    ));
    fusion_rows.push(eval_fusion(
        "M2: Global PageRank",
        "M2: Global PageRank only",
        &pr_res.scores,
        ms_pr,
    ));
    fusion_rows.push(eval_fusion(
        "M3: PPR (alpha=0.85, 2 seeds)",
        "M3: PPR ($\\alpha=0.85$, 2 seeds)",
        &ppr_res.scores,
        ms_ppr,
    ));

    // M4: 16-feature raw Isolation Forest
    let t_f4 = Instant::now();
    let feat_cfg_raw = FeaturePipelineConfig {
        standardize: false,
        min_tx_for_benford: 20,
        structuring: base_struct_cfg,
        cycles: cycle_cfg,
        layering: layering_cfg,
        pagerank: pr_cfg,
    };
    let feat_raw = AccountFeatureBuilder::build_feature_matrix_from_reports(
        &ledger.graph,
        &struct_rep,
        &cyc_rep,
        &lay_rep,
        &pr_res,
        Some(&ppr_res),
        &feat_cfg_raw,
    )?;
    let if_cfg = IForestConfig {
        num_trees: 200,
        subsample_size: 256,
        max_depth: None,
        seed: MASTER_SEED ^ 0xF005_0001,
        harmonic_mode: HarmonicMode::EulerMascheroni,
        contamination: None,
        score_threshold: 0.60,
        num_threads: threads,
    };
    let forest_raw = IsolationForest::fit(&feat_raw, if_cfg)?;
    let anom_raw = forest_raw.score_matrix(&feat_raw)?;
    let ms_f4 = ms_struct + ms_motifs + ms_pr + ms_ppr + t_f4.elapsed().as_secs_f64() * 1_000.0;
    fusion_rows.push(eval_fusion(
        "M4: 16-feat iForest (raw)",
        "M4: 16-feat iForest (raw)",
        &anom_raw.scores,
        ms_f4,
    ));

    // M5: 16-feature Welford z-standardized Isolation Forest
    let t_f5 = Instant::now();
    let feat_cfg_std = FeaturePipelineConfig {
        standardize: true,
        ..feat_cfg_raw
    };
    let feat_std = AccountFeatureBuilder::build_feature_matrix_from_reports(
        &ledger.graph,
        &struct_rep,
        &cyc_rep,
        &lay_rep,
        &pr_res,
        Some(&ppr_res),
        &feat_cfg_std,
    )?;
    let forest_std = IsolationForest::fit(&feat_std, if_cfg)?;
    let anom_std = forest_std.score_matrix(&feat_std)?;
    let ms_f5 = ms_struct + ms_motifs + ms_pr + ms_ppr + t_f5.elapsed().as_secs_f64() * 1_000.0;
    fusion_rows.push(eval_fusion(
        "M5: 16-feat iForest (z-std)",
        "M5: 16-feat iForest (Welford $z$-std)",
        &anom_std.scores,
        ms_f5,
    ));

    // 4. Benford forensic audit of the full policy ledger.
    let benford_rep = BenfordAnalyzer::analyze_suite_with_threads(
        ledger.graph.all_amounts(),
        &BenfordConfig::default(),
        threads,
    )?;

    Ok(PolicyExerciseReport {
        regime_rows,
        ppr_sens_rows,
        fusion_rows,
        benford_rep,
        num_vertices: n_v,
        num_edges: n_e,
    })
}

// ===========================================================================
// Optional Live Parity Verification against benchmarks/data/parity.csv
// ===========================================================================

fn run_optional_parity_check(threads: usize) -> Result<()> {
    let parity_path = Path::new("benchmarks/data/parity.csv");
    if !parity_path.exists() {
        println!(
            "\n[Optional Parity Check] benchmarks/data/parity.csv not found relative to CWD; skipped."
        );
        return Ok(());
    }

    let t0 = Instant::now();
    let graph = read_transaction_graph_csv(
        parity_path,
        "src",
        "dst",
        "amount",
        Some("timestamp"),
        true,
        GraphBuildOptions::default(),
    )?;
    let struct_rep =
        StructuringDetector::detect_with_threads(&graph, &StructuringConfig::default(), threads)?;
    let cyc_rep =
        MotifDetector::detect_cycles_with_threads(&graph, &CycleConfig::default(), threads)?;
    let lay_rep = MotifDetector::detect_layering_chains_with_threads(
        &graph,
        &LayeringConfig::default(),
        threads,
    )?;
    let benford_rep = BenfordAnalyzer::analyze_suite_with_threads(
        graph.all_amounts(),
        &BenfordConfig::default(),
        threads,
    )?;
    let prepared = PreparedPageRankGraph::prepare(&graph, EdgeWeightMode::AmountWeighted, threads)?;
    let pr_cfg = PageRankConfig {
        num_threads: threads,
        ..PageRankConfig::default()
    };
    let pr_res = prepared.pagerank(&pr_cfg)?;
    let seed_a = graph
        .vertex_id("acct_0000")
        .ok_or_else(|| AmlgraphError::UnknownAccount {
            account_id: "acct_0000".to_string(),
        })?;
    let seed_b = graph
        .vertex_id("acct_0001")
        .ok_or_else(|| AmlgraphError::UnknownAccount {
            account_id: "acct_0001".to_string(),
        })?;
    let ppr_res = prepared.personalized_pagerank(
        &[
            PprSeed {
                vertex: seed_a,
                weight: 1.0,
            },
            PprSeed {
                vertex: seed_b,
                weight: 1.0,
            },
        ],
        &pr_cfg,
    )?;
    let feat = AccountFeatureBuilder::build_feature_matrix_from_reports(
        &graph,
        &struct_rep,
        &cyc_rep,
        &lay_rep,
        &pr_res,
        Some(&ppr_res),
        &FeaturePipelineConfig {
            pagerank: pr_cfg,
            ..FeaturePipelineConfig::default()
        },
    )?;
    let forest = IsolationForest::fit(
        &feat,
        IForestConfig {
            num_threads: threads,
            ..IForestConfig::default()
        },
    )?;
    let anom = forest.score_matrix(&feat)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let parity_ok = struct_rep.fan_in_alerts.len() == 2
        && struct_rep.fan_out_alerts.len() == 2
        && cyc_rep.total_cycles == 196
        && lay_rep.total_chains == 5
        && pr_res.converged
        && ppr_res.converged;

    println!("\n=== Optional Live Parity Check (benchmarks/data/parity.csv) ===");
    println!(
        "V={} E={} | fan_in={} fan_out={} | topo_cycles={} | layering={} | PR iters={} | PPR iters={} | D1 MAD={:.6} | c(psi)={:.6} | {:.2} ms | status={}",
        graph.num_vertices(),
        graph.num_edges(),
        struct_rep.fan_in_alerts.len(),
        struct_rep.fan_out_alerts.len(),
        cyc_rep.total_cycles,
        lay_rep.total_chains,
        pr_res.iterations,
        ppr_res.iterations,
        benford_rep.first_digit.mad,
        anom.c_psi,
        elapsed_ms,
        if parity_ok { "PASS" } else { "MISMATCH" }
    );
    Ok(())
}

// ===========================================================================
// Part III: Publication-Ready LaTeX Tables
// ===========================================================================

fn print_latex_tables(
    benford_cells: &[BenfordCellSummary],
    net_scales: &[NetworkScaleSummary],
    regime_rows: &[PolicyRegimeRow],
    fusion_rows: &[FusionModelRow],
) {
    println!("\n% === BEGIN TABLE 1: MONTE CARLO BENFORD SIZE & POWER ===");
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Monte Carlo Finite-Sample Size, Power, Bias, RMSE, and 95\% CI Coverage of Benford Forensics under BSA Structuring Contamination ($R = {MC_BENFORD_REPS}$ Replications per Cell)}}"
    );
    println!(r"\label{{tab:mc_benford_size_power}}");
    println!(r"\small");
    println!(r"\setlength{{\tabcolsep}}{{4.2pt}}");
    println!(r"\begin{{tabular}}{{rrrrrrrrrrr}}");
    println!(r"\toprule");
    println!(
        r"$N$ & $\delta$ & \multicolumn{{3}}{{c}}{{$p_1(9)$ Estimator}} & \multicolumn{{2}}{{c}}{{Mantissa $\bar{{m}}$}} & \multicolumn{{3}}{{c}}{{Reject Rate ($\alpha=0.05$)}} & Mean \\"
    );
    println!(r"\cmidrule(lr){{3-5}} \cmidrule(lr){{6-7}} \cmidrule(lr){{8-10}}");
    println!(
        r" & (\%) & Bias & RMSE & Cov.95 & RMSE & Cov.95 & $D_1\ \chi^2$ & $D_{{12}}\ \chi^2$ & Arc & $\mathrm{{MAD}}_{{D_1}}$ \\"
    );
    println!(r"\midrule");
    for (idx, c) in benford_cells.iter().enumerate() {
        if idx > 0 && idx % MC_BENFORD_DELTAS.len() == 0 {
            println!(r"\addlinespace[3pt]");
        }
        println!(
            "{} & {:.1} & {:+.4} & {:.4} & {:.3} & {:.4} & {:.3} & {:.3} & {:.3} & {:.3} & {:.5} \\\\",
            c.n,
            c.delta * 100.0,
            c.p1_d9_bias,
            c.p1_d9_rmse,
            c.p1_d9_cov95,
            c.m_rmse,
            c.m_cov95,
            c.rej_d1_chi2,
            c.rej_d12_chi2,
            c.rej_arc,
            c.mean_mad_d1
        );
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}\footnotesize");
    println!(
        r"\item \emph{{Notes:}} Null DGP ($\delta = 0\%$) draws $X_i = 10^{{U_i}}$ with $U_i \sim U(1, 6)$ (exact Benford scale mixture, $p_1(9) = \log_{{10}}(10/9) \approx 0.04576$, $\mu_m = 0.5000$). Contaminated DGP replaces share $\delta$ with structured sub-CTR payments $U(\$8{{,}}500, \$9{{,}}999)$. Cov.95 denotes empirical coverage of nominal 95\% Wald/normal confidence intervals against exact analytical mixture targets. Under $\delta = 0\%$, rejection rates report empirical size; under $\delta > 0\%$, empirical power. Master seed: \texttt{{0x{MASTER_SEED:016X}}}."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!("% === END TABLE 1 ===");

    println!("\n% === BEGIN TABLE 2: MONTE CARLO NETWORK AML ESTIMATORS ===");
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Monte Carlo Finite-Sample Performance of Network AML Estimators Across Graph Scales ($R = {MC_NET_REPS}$ Replications per Scale, 13 Planted Syndicate Accounts)}}"
    );
    println!(r"\label{{tab:mc_network_aml}}");
    println!(r"\small");
    println!(r"\setlength{{\tabcolsep}}{{4.0pt}}");
    println!(r"\begin{{tabular}}{{rrrrrrrrrr}}");
    println!(r"\toprule");
    println!(
        r"$V$ & $\bar{{E}}$ & Hub Rec. & BG FPR & $\sigma(S)$ RMSE & 3-Cyc. Rec. & 4-Lay. Rec. & PPR Lift & Max Banach $L_1$ & iForest AUC [95\% CI] \\"
    );
    println!(r"\midrule");
    for s in net_scales {
        println!(
            "{} & {:.0} & {:.3} & {:.4} & {:.2e} & {:.3} & {:.3} & {:.1}$\\times$ & {:.2e} & {:.4} [{:.4}, {:.4}] \\\\",
            s.num_vertices,
            s.avg_edges,
            s.hub_recall,
            s.bg_fpr,
            s.intensity_rmse,
            s.cycle_recall,
            s.layering_recall,
            s.mean_ppr_lift,
            s.max_ppr_bound,
            s.auc_mean,
            s.auc_ci_lo,
            s.auc_ci_hi
        );
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}\footnotesize");
    println!(
        r"\item \emph{{Notes:}} Each replication generates $E_{{\mathrm{{bg}}}} = 8V$ log-uniform background edges over 30 days plus one disjoint 13-account syndicate (4-mule fan-in structuring hub, temporal 3-cycle, and 4-hop layering chain linked downstream of the hub). PPR uses $\alpha = 0.85$, $\varepsilon = 10^{{-12}}$, \texttt{{AmountWeighted}} transitions, and \texttt{{DanglingPolicy::Personalization}} seeded at hub $v = 0$. Isolation Forest fits $T = 100$ trees ($\psi = 256$) on the 16-feature Weber et al. (2019) matrix; 95\% CI reports the empirical 2.5th--97.5th percentile across replications."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!("% === END TABLE 2 ===");

    println!("\n% === BEGIN TABLE 3: WORKED POLICY & SURVEILLANCE FUSION EXERCISE ===");
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Worked Policy Exercise: BSA Structuring Threshold Comparative Statics and Multi-Signal AML Surveillance Fusion ($V = {POLICY_V}$, 35 Illicit Accounts, 15 Legitimate Corporate Batches)}}"
    );
    println!(r"\label{{tab:policy_surveillance}}");
    println!(r"\small");
    println!(r"\setlength{{\tabcolsep}}{{4.5pt}}");
    println!(r"\begin{{tabular}}{{lccccccr}}");
    println!(r"\toprule");
    println!(
        r"\multicolumn{{8}}{{l}}{{\emph{{Panel A: BSA Structuring Band \& Rolling Window Comparative Statics (5 True Hubs)}}}} \\"
    );
    println!(r"\midrule");
    println!(
        r"Policy Regime & Band & Window & Alerts & True Hubs & False Pos. & Prec. / Rec. / F1 & ms \\"
    );
    println!(r"\midrule");
    for r in regime_rows {
        println!(
            "{} & {} & {} & {} & {} & {} & {:.3} / {:.3} / {:.3} & {:.2} \\\\",
            r.latex_label,
            r.band_str,
            r.window_str,
            r.total_alerts,
            r.true_hubs,
            r.false_pos,
            r.precision,
            r.recall,
            r.f1,
            r.elapsed_ms
        );
    }
    println!(r"\midrule");
    println!(
        r"\multicolumn{{8}}{{l}}{{\emph{{Panel B: Multi-Signal Surveillance Fusion (All 35 Illicit Accounts \& 33 Unseeded Accounts)}}}} \\"
    );
    println!(r"\midrule");
    println!(
        r"Model & ROC-AUC & PR-AUC & Rec.@35 & Prec.@35 & Unseed. AUC & Unseed. PR-AUC & ms \\"
    );
    println!(r"\midrule");
    for m in fusion_rows {
        println!(
            "{} & {:.4} & {:.4} & {:.3} & {:.3} & {:.4} & {:.4} & {:.2} \\\\",
            m.latex_label,
            m.auc_all,
            m.ap_all,
            m.recall_at_35,
            m.precision_at_35,
            m.auc_unseeded,
            m.ap_unseeded,
            m.elapsed_ms
        );
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}\footnotesize");
    println!(
        r"\item \emph{{Notes:}} Panel A varies the near-CTR structuring band, rolling window $\Delta t$, minimum transaction count $m_{{\min}}$ (3 except Regime E = 4), and minimum distinct counterparties $k_{{\min}}$ (2 except Regime E = 3). Fifteen legitimate corporate vendor batch accounts transact inside [\$8{{,}}100, \$8{{,}}700] to induce realistic compliance false positives. Panel B scores all $V = {POLICY_V}$ accounts; M3--M5 use two confirmed SAR seeds (accounts 0 and 15), and ``Unseed.'' columns exclude those two seeds to measure out-of-sample illicit discovery."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!("% === END TABLE 3 ===");
}

fn main() -> Result<()> {
    let wall_start = Instant::now();
    let threads = default_num_threads();
    let z975 = normal_inv_cdf(0.975)?;

    println!("================================================================================");
    println!("  amlgraph-rs — Deepening Pass 3: PhD Empirical Replication & Monte Carlo Study");
    println!("  Master seed: 0x{MASTER_SEED:016X} | Threads: {threads} | z_0.975: {z975:.6}");
    println!("================================================================================");

    // --- Part I-A: Monte Carlo Benford Forensics ---
    let t_ba = Instant::now();
    let mut benford_cells = Vec::with_capacity(MC_BENFORD_NS.len() * MC_BENFORD_DELTAS.len());
    let mut cell_idx = 0_usize;
    for &n in &MC_BENFORD_NS {
        for &delta in &MC_BENFORD_DELTAS {
            benford_cells.push(run_benford_mc_cell(cell_idx, n, delta, z975, threads)?);
            cell_idx += 1;
        }
    }
    verify_benford_mc_sanity(&benford_cells)?;
    let ms_ba = t_ba.elapsed().as_secs_f64() * 1_000.0;

    println!("\n=== Part I-A: Monte Carlo Benford Forensics (R={MC_BENFORD_REPS} reps/cell, {ms_ba:.1} ms) ===");
    println!(
        "{:>6} {:>6} | {:>8} {:>8} {:>6} | {:>8} {:>8} {:>6} | {:>6} {:>6} {:>6} | {:>7} {:>7} {:>6}",
        "N", "delta%", "d9_bias", "d9_rmse", "d9_cov", "m_bias", "m_rmse", "m_cov", "D1_rej", "D12_rj", "Arc_rj", "MAD_D1", "MAD_12", "NC_D1"
    );
    for c in &benford_cells {
        println!(
            "{:>6} {:>5.1}% | {:>+8.5} {:>8.5} {:>6.3} | {:>+8.5} {:>8.5} {:>6.3} | {:>6.3} {:>6.3} {:>6.3} | {:>7.5} {:>7.5} {:>6.3}",
            c.n,
            c.delta * 100.0,
            c.p1_d9_bias,
            c.p1_d9_rmse,
            c.p1_d9_cov95,
            c.m_bias,
            c.m_rmse,
            c.m_cov95,
            c.rej_d1_chi2,
            c.rej_d12_chi2,
            c.rej_arc,
            c.mean_mad_d1,
            c.mean_mad_d12,
            c.nonconform_d1_rate
        );
    }

    // --- Part I-B: Monte Carlo Network AML Estimators ---
    let mut net_scales = Vec::with_capacity(MC_NET_VS.len());
    for (idx, &v) in MC_NET_VS.iter().enumerate() {
        net_scales.push(run_network_mc_scale(idx, v, threads)?);
    }
    println!("\n=== Part I-B: Monte Carlo Network AML Estimators (R={MC_NET_REPS} reps/scale) ===");
    println!(
        "{:>5} {:>7} | {:>6} {:>7} {:>7} {:>9} {:>9} | {:>6} {:>6} | {:>8} {:>9} | {:>6} {:>6} {:>6} {:>7} | {:>7}",
        "V", "avg_E", "HubRec", "BG_FPR", "sig_mu", "sig_bias", "sig_rmse", "3Cyc", "4Lay", "PPR_lift", "MaxBanach", "AUC", "AUC_sd", "P@13", "sep", "ms"
    );
    for s in &net_scales {
        println!(
            "{:>5} {:>7.0} | {:>6.3} {:>7.4} {:>7.4} {:>+9.2e} {:>9.2e} | {:>6.3} {:>6.3} | {:>7.1}x {:>9.2e} | {:>6.4} {:>6.4} {:>6.3} {:>7.4} | {:>7.1}",
            s.num_vertices,
            s.avg_edges,
            s.hub_recall,
            s.bg_fpr,
            s.mean_intensity,
            s.intensity_bias,
            s.intensity_rmse,
            s.cycle_recall,
            s.layering_recall,
            s.mean_ppr_lift,
            s.max_ppr_bound,
            s.auc_mean,
            s.auc_sd,
            s.p13_mean,
            s.score_sep_mean,
            s.elapsed_ms
        );
    }

    // --- Part II: Worked Policy & Research Exercise ---
    let PolicyExerciseReport {
        regime_rows,
        ppr_sens_rows,
        fusion_rows,
        benford_rep: policy_benford,
        num_vertices: pol_v,
        num_edges: pol_e,
    } = run_policy_exercise(threads)?;
    println!(
        "\n=== Part II-A: BSA Structuring Policy Counterfactuals (V={pol_v}, E={pol_e}, 5 true hubs, 15 legit batches) ==="
    );
    println!(
        "{:<18} {:<12} {:>6} {:>4} {:>4} | {:>6} {:>5} {:>4} | {:>6} {:>6} {:>6} | {:>6}",
        "Regime",
        "Band",
        "Window",
        "mMin",
        "kMin",
        "Alerts",
        "True",
        "FP",
        "Prec",
        "Rec",
        "F1",
        "ms"
    );
    for r in &regime_rows {
        println!(
            "{:<18} {:<12} {:>6} {:>4} {:>4} | {:>6} {:>5} {:>4} | {:>6.3} {:>6.3} {:>6.3} | {:>6.2}",
            r.label,
            r.band_str.replace("\\$", "$"),
            r.window_str,
            r.min_tx,
            r.min_cp,
            r.total_alerts,
            r.true_hubs,
            r.false_pos,
            r.precision,
            r.recall,
            r.f1,
            r.elapsed_ms
        );
    }

    println!(
        "\n=== Part II-B: PPR Damping & Weighting Sensitivity (33 unseeded illicit accounts) ==="
    );
    println!(
        "{:<18} {:>7} {:>6} {:>10} | {:>8} {:>8} {:>8}",
        "WeightMode", "damping", "iters", "Banach_L1", "AUC_u", "PR_AUC_u", "Rec@35_u"
    );
    for p in &ppr_sens_rows {
        println!(
            "{:<18} {:>7.2} {:>6} {:>10.2e} | {:>8.4} {:>8.4} {:>8.3}",
            p.weight_label,
            p.damping,
            p.iters,
            p.banach_bound,
            p.auc_unseeded,
            p.ap_unseeded,
            p.recall_at_35_unseeded
        );
    }

    println!(
        "\n=== Part II-C: Multi-Signal Surveillance Fusion (All 35 illicit & {POLICY_UNSEEDED_COUNT} unseeded) ==="
    );
    println!(
        "{:<30} | {:>7} {:>7} {:>7} {:>7} | {:>7} {:>7} | {:>7}",
        "Model", "AUC", "PR-AUC", "Rec@35", "Prec@35", "AUC_u", "AP_u", "ms"
    );
    for m in &fusion_rows {
        println!(
            "{:<30} | {:>7.4} {:>7.4} {:>7.3} {:>7.3} | {:>7.4} {:>7.4} | {:>7.2}",
            m.label,
            m.auc_all,
            m.ap_all,
            m.recall_at_35,
            m.precision_at_35,
            m.auc_unseeded,
            m.ap_unseeded,
            m.elapsed_ms
        );
    }

    println!(
        "\n=== Part II-D: Benford Forensic Audit of Policy Ledger (N={}) ===",
        policy_benford.used_count
    );
    println!(
        "D1:  chi2={:>8.3} (p={:.3e}) | MAD={:.6} ({})",
        policy_benford.first_digit.chi2_stat,
        policy_benford.first_digit.chi2_pvalue,
        policy_benford.first_digit.mad,
        policy_benford.first_digit.conformity
    );
    println!(
        "D2:  chi2={:>8.3} (p={:.3e}) | MAD={:.6} ({})",
        policy_benford.second_digit.chi2_stat,
        policy_benford.second_digit.chi2_pvalue,
        policy_benford.second_digit.mad,
        policy_benford.second_digit.conformity
    );
    println!(
        "D12: chi2={:>8.3} (p={:.3e}) | MAD={:.6} ({})",
        policy_benford.first_two_digits.chi2_stat,
        policy_benford.first_two_digits.chi2_pvalue,
        policy_benford.first_two_digits.mad,
        policy_benford.first_two_digits.conformity
    );
    println!(
        "Mantissa Arc: L2={:.6} (p={:.3e}) | mean={:.5} | var={:.5} | OOM={:.2}",
        policy_benford.mantissa_arc.l2_stat,
        policy_benford.mantissa_arc.rayleigh_pvalue,
        policy_benford.mantissa_arc.mean_mantissa,
        policy_benford.mantissa_arc.variance_mantissa,
        policy_benford.mantissa_arc.order_of_magnitude
    );
    let mut top_d12: Vec<_> = policy_benford
        .first_two_digits
        .digits
        .iter()
        .filter(|d| d.deviation > 0.0)
        .copied()
        .collect();
    top_d12.sort_by(|a, b| {
        b.z_statistic
            .total_cmp(&a.z_statistic)
            .then_with(|| a.digit.cmp(&b.digit))
    });
    print!("Top-5 positive D12 Z-spikes:");
    for d in top_d12.iter().take(5) {
        print!(
            " d={} (Z={:.2}, obs={})",
            d.digit, d.z_statistic, d.observed_count
        );
    }
    println!();

    // --- Optional Live Parity Verification ---
    run_optional_parity_check(threads)?;

    // --- Part III: Publication-Ready LaTeX Tables ---
    print_latex_tables(&benford_cells, &net_scales, &regime_rows, &fusion_rows);

    println!(
        "\nCompleted full PhD replication & Monte Carlo suite in {:.2} s (sanity checks: PASS).",
        wall_start.elapsed().as_secs_f64()
    );
    Ok(())
}
