//! Comprehensive integration, analytical parity, finite-difference calculus,
//! Monte Carlo coverage, numerical invariance, and edge-case robustness tests
//! for `amlgraph-core`.

use std::collections::HashSet;
use std::env;
use std::path::Path;

use amlgraph_core::benford::{BenfordAnalyzer, BenfordConfig, BenfordTestKind, ConformityLevel};
use amlgraph_core::error::AmlgraphError;
use amlgraph_core::features::{AccountFeatureBuilder, FeaturePipelineConfig};
use amlgraph_core::graph::{
    GraphBuildOptions, IndexedTransaction, TransactionGraph, TransactionGraphBuilder,
    TransactionRecord,
};
use amlgraph_core::iforest::{FeatureMatrix, IForestConfig, IsolationForest};
use amlgraph_core::io::{
    inspect_csv_headers, parse_csv_line, parse_timestamp_or_date, read_cms_open_payments_csv,
    read_feature_matrix_csv, read_feature_matrix_from_reader, read_numeric_column,
    read_numeric_column_from_reader, read_transaction_graph_csv, read_transactions_from_reader,
    JsonValue,
};
use amlgraph_core::linalg::{
    bst_average_path_length, chi2_cdf, chi2_inv_cdf, csr_matvec, dot_neumaier, erf, erfc,
    harmonic_euler, harmonic_exact, l1_distance, l1_norm, l2_norm, linf_distance, ln_gamma,
    log_sum_exp, lu_solve, normal_cdf, normal_inv_cdf, normal_two_sided_pvalue,
    regularized_gamma_p, regularized_gamma_q, KahanSum, WelfordStats,
};
use amlgraph_core::motifs::{CycleConfig, CycleMode, LayeringConfig, MotifDetector};
use amlgraph_core::pagerank::{
    DanglingPolicy, EdgeWeightMode, PageRankConfig, PageRankSolver, PprSeed, PreparedPageRankGraph,
};
use amlgraph_core::rng::Xoshiro256PlusPlus;
use amlgraph_core::structuring::{StructuringConfig, StructuringDetector};

fn build_exact_transition_matrix(
    edges: &[IndexedTransaction],
    n: usize,
    mode: EdgeWeightMode,
    dangling_dist: &[f64],
) -> Vec<Vec<f64>> {
    let mut mat = vec![vec![0.0_f64; n]; n];
    match mode {
        EdgeWeightMode::AmountWeighted => {
            for e in edges {
                mat[e.src][e.dst] += e.amount;
            }
        }
        EdgeWeightMode::UnweightedMultigraph => {
            for e in edges {
                mat[e.src][e.dst] += 1.0;
            }
        }
        EdgeWeightMode::UnweightedSimple => {
            for e in edges {
                mat[e.src][e.dst] = 1.0;
            }
        }
    }
    for row in &mut mat {
        let sum: f64 = row.iter().sum();
        if sum > 0.0 {
            for cell in row.iter_mut() {
                *cell /= sum;
            }
        } else {
            row.copy_from_slice(dangling_dist);
        }
    }
    mat
}

fn solve_exact_pagerank_system(p_tilde: &[Vec<f64>], v: &[f64], alpha: f64) -> Vec<f64> {
    let n = v.len();
    let mut a = vec![0.0_f64; n * n];
    let mut rhs = vec![0.0_f64; n];
    for i in 0..n {
        rhs[i] = (1.0 - alpha) * v[i];
        for j in 0..n {
            let eye = if i == j { 1.0 } else { 0.0 };
            a[i * n + j] = eye - alpha * p_tilde[j][i];
        }
    }
    lu_solve(&a, &rhs, n).expect("exact linear solve")
}

// ============================================================================
// Category A: Exact Closed-Form Analytical Solutions (<= 1e-10)
// ============================================================================

#[test]
fn analytical_pagerank_exact_closed_form_across_weight_modes() {
    // 4-vertex directed multigraph with parallel edges (0->1) and dangling sink (vertex 3).
    let edges = vec![
        IndexedTransaction {
            src: 0,
            dst: 1,
            amount: 300.0,
            timestamp: 10,
        },
        IndexedTransaction {
            src: 0,
            dst: 1,
            amount: 100.0,
            timestamp: 20,
        },
        IndexedTransaction {
            src: 0,
            dst: 2,
            amount: 100.0,
            timestamp: 30,
        },
        IndexedTransaction {
            src: 1,
            dst: 2,
            amount: 50.0,
            timestamp: 40,
        },
        IndexedTransaction {
            src: 2,
            dst: 0,
            amount: 75.0,
            timestamp: 50,
        },
        IndexedTransaction {
            src: 2,
            dst: 3,
            amount: 25.0,
            timestamp: 60,
        },
    ];
    let graph = TransactionGraph::from_indexed_edges(4, &edges, GraphBuildOptions::default())
        .expect("graph");
    let v_unif = [0.25_f64; 4];

    for mode in [
        EdgeWeightMode::AmountWeighted,
        EdgeWeightMode::UnweightedMultigraph,
        EdgeWeightMode::UnweightedSimple,
    ] {
        for &alpha in &[0.50, 0.85, 0.92] {
            let cfg = PageRankConfig {
                damping: alpha,
                tolerance: 1.0e-13,
                max_iterations: 2000,
                weight_mode: mode,
                ..PageRankConfig::default()
            };
            let res = PageRankSolver::pagerank(&graph, &cfg).expect("pagerank");
            assert!(res.converged);
            let p_tilde = build_exact_transition_matrix(&edges, 4, mode, &v_unif);
            let exact = solve_exact_pagerank_system(&p_tilde, &v_unif, alpha);
            let err_l1 = l1_distance(&res.scores, &exact).expect("l1");
            let err_linf = linf_distance(&res.scores, &exact).expect("linf");
            assert!(
                err_l1 < 1.0e-11 && err_linf < 1.0e-11,
                "mode={mode:?} alpha={alpha}: l1={err_l1:.3e} linf={err_linf:.3e}"
            );
            assert!(err_l1 <= res.error_bound_l1 + 1.0e-14);
        }
    }
}

#[test]
fn analytical_ppr_resolvent_and_superposition_linearity() {
    let edges = vec![
        IndexedTransaction {
            src: 0,
            dst: 1,
            amount: 60.0,
            timestamp: 1,
        },
        IndexedTransaction {
            src: 0,
            dst: 2,
            amount: 40.0,
            timestamp: 2,
        },
        IndexedTransaction {
            src: 1,
            dst: 3,
            amount: 90.0,
            timestamp: 3,
        },
        IndexedTransaction {
            src: 1,
            dst: 4,
            amount: 10.0,
            timestamp: 4,
        },
        IndexedTransaction {
            src: 2,
            dst: 0,
            amount: 50.0,
            timestamp: 5,
        },
        IndexedTransaction {
            src: 3,
            dst: 2,
            amount: 80.0,
            timestamp: 6,
        },
        // Vertex 4 is a dangling sink.
    ];
    let graph = TransactionGraph::from_indexed_edges(5, &edges, GraphBuildOptions::default())
        .expect("graph");
    let alpha = 0.85_f64;
    let cfg_unif = PageRankConfig {
        damping: alpha,
        tolerance: 1.0e-13,
        max_iterations: 2000,
        dangling_policy: DanglingPolicy::Uniform,
        ..PageRankConfig::default()
    };

    let r0 = PageRankSolver::personalized_pagerank(
        &graph,
        &[PprSeed {
            vertex: 0,
            weight: 1.0,
        }],
        &cfg_unif,
    )
    .expect("ppr v0");
    let r1 = PageRankSolver::personalized_pagerank(
        &graph,
        &[PprSeed {
            vertex: 1,
            weight: 1.0,
        }],
        &cfg_unif,
    )
    .expect("ppr v1");

    // Convex combination of seed vectors satisfies exact superposition when the dangling
    // distribution is fixed (Uniform) so P_tilde does not depend on v.
    let lam = 0.35_f64;
    let r_mix_unif = PageRankSolver::personalized_pagerank(
        &graph,
        &[
            PprSeed {
                vertex: 0,
                weight: lam,
            },
            PprSeed {
                vertex: 1,
                weight: 1.0 - lam,
            },
        ],
        &cfg_unif,
    )
    .expect("ppr mix unif");

    for i in 0..5 {
        let linear_comb = lam * r0.scores[i] + (1.0 - lam) * r1.scores[i];
        assert!(
            (r_mix_unif.scores[i] - linear_comb).abs() < 1.0e-12,
            "superposition mismatch at vertex {i}"
        );
    }

    // Verify exact resolvent equation: (I - alpha * P_tilde^T) r_mix = (1 - alpha) v_mix
    // under DanglingPolicy::Personalization as well.
    let cfg_pers = PageRankConfig {
        dangling_policy: DanglingPolicy::Personalization,
        ..cfg_unif
    };
    let r_mix = PageRankSolver::personalized_pagerank(
        &graph,
        &[
            PprSeed {
                vertex: 0,
                weight: lam,
            },
            PprSeed {
                vertex: 1,
                weight: 1.0 - lam,
            },
        ],
        &cfg_pers,
    )
    .expect("ppr mix pers");
    let v_mix = [lam, 1.0 - lam, 0.0, 0.0, 0.0];
    let p_tilde = build_exact_transition_matrix(&edges, 5, EdgeWeightMode::AmountWeighted, &v_mix);
    let exact = solve_exact_pagerank_system(&p_tilde, &v_mix, alpha);
    assert!(l1_distance(&r_mix.scores, &exact).expect("l1") < 1.0e-11);
}

#[test]
fn analytical_ppr_by_accounts_and_uniform_dangling_closed_form() {
    let mut b = TransactionGraphBuilder::new();
    b.add_transaction("ACC_A", "ACC_B", 100.0, 1).expect("t");
    b.add_transaction("ACC_B", "ACC_C", 100.0, 2).expect("t");
    // ACC_C is dangling.
    let g = b.build().expect("g");

    let cfg = PageRankConfig {
        damping: 0.80,
        tolerance: 1.0e-13,
        max_iterations: 1000,
        dangling_policy: DanglingPolicy::Uniform,
        ..PageRankConfig::default()
    };
    let res = PageRankSolver::personalized_pagerank_by_accounts(&g, &[("ACC_A", 1.0)], &cfg)
        .expect("ppr by accounts");

    // Analytical closed form for A -> B -> C (C uniform dangling):
    // r_A = 0.2 + 0.8*(1/3)*r_C
    // r_B = 0.8*r_A + 0.8*(1/3)*r_C
    // r_C = 0.8*r_B + 0.8*(1/3)*r_C => (1 - 4/15) r_C = 4/5 r_B => r_C = (12/11) r_B
    let a = g.vertex_id("ACC_A").expect("A");
    let b_idx = g.vertex_id("ACC_B").expect("B");
    let c = g.vertex_id("ACC_C").expect("C");
    // Exact linear solve:
    let edges = [
        IndexedTransaction {
            src: a,
            dst: b_idx,
            amount: 100.0,
            timestamp: 1,
        },
        IndexedTransaction {
            src: b_idx,
            dst: c,
            amount: 100.0,
            timestamp: 2,
        },
    ];
    let mut v = [0.0_f64; 3];
    v[a] = 1.0;
    let p_tilde =
        build_exact_transition_matrix(&edges, 3, EdgeWeightMode::AmountWeighted, &[1.0 / 3.0; 3]);
    let exact = solve_exact_pagerank_system(&p_tilde, &v, 0.80);
    assert!(linf_distance(&res.scores, &exact).expect("linf") < 1.0e-12);
}

#[test]
fn analytical_benford_probabilities_chi2_g_mad_and_z_exact() {
    // Expected probability sums must equal 1.0 to machine precision.
    let d1_sum: f64 = (1..=9_u8)
        .map(|d| BenfordAnalyzer::expected_prob(BenfordTestKind::FirstDigit, d).expect("p1"))
        .sum();
    let d2_sum: f64 = (0..=9_u8)
        .map(|d| BenfordAnalyzer::expected_prob(BenfordTestKind::SecondDigit, d).expect("p2"))
        .sum();
    let d12_sum: f64 = (10..=99_u8)
        .map(|d| BenfordAnalyzer::expected_prob(BenfordTestKind::FirstTwoDigits, d).expect("p12"))
        .sum();
    assert!((d1_sum - 1.0).abs() < 1.0e-14);
    assert!((d2_sum - 1.0).abs() < 1.0e-14);
    assert!((d12_sum - 1.0).abs() < 1.0e-14);

    // Construct an exact N=100 sample: 40 values starting with '10' (10.0),
    // 20 starting with '25' (25.0), 40 starting with '99' (99.0).
    let mut vals = Vec::with_capacity(100);
    vals.extend(std::iter::repeat_n(10.0_f64, 40));
    vals.extend(std::iter::repeat_n(25.0_f64, 20));
    vals.extend(std::iter::repeat_n(99.0_f64, 40));

    let rep = BenfordAnalyzer::analyze_suite(&vals, &BenfordConfig::default()).expect("suite");
    let n = 100.0_f64;

    // Independent manual verification of D1 chi2, G, MAD, and Z_9.
    let mut obs_d1 = [0.0_f64; 9];
    obs_d1[0] = 40.0; // digit 1
    obs_d1[1] = 20.0; // digit 2
    obs_d1[8] = 40.0; // digit 9
    let mut chi2 = 0.0_f64;
    let mut g_stat = 0.0_f64;
    let mut mad = 0.0_f64;
    for (idx, &o) in obs_d1.iter().enumerate() {
        let d = (idx + 1) as u8;
        let p = (1.0 + 1.0 / f64::from(d)).log10();
        let e = n * p;
        chi2 += (o - e).powi(2) / e;
        if o > 0.0 {
            g_stat += 2.0 * o * (o / e).ln();
        }
        mad += (o / n - p).abs() / 9.0;
    }
    let p9 = (1.0 + 1.0 / 9.0_f64).log10();
    let expected_z9 = ((0.40 - p9).abs() - 0.5 / n) / (p9 * (1.0 - p9) / n).sqrt();

    assert!((rep.first_digit.chi2_stat - chi2).abs() < 1.0e-12);
    assert!((rep.first_digit.g_stat - g_stat).abs() < 1.0e-12);
    assert!((rep.first_digit.mad - mad).abs() < 1.0e-14);
    assert!((rep.first_digit.digits[8].z_statistic - expected_z9).abs() < 1.0e-12);
    assert_eq!(rep.first_digit.conformity, ConformityLevel::Nonconformity);
}

#[test]
fn analytical_benford_nigrini_mad_classification_boundaries() {
    assert_eq!(
        ConformityLevel::classify_mad(BenfordTestKind::FirstDigit, 0.0060),
        ConformityLevel::Close
    );
    assert_eq!(
        ConformityLevel::classify_mad(BenfordTestKind::FirstDigit, 0.0060001),
        ConformityLevel::Acceptable
    );
    assert_eq!(
        ConformityLevel::classify_mad(BenfordTestKind::FirstDigit, 0.0120),
        ConformityLevel::Acceptable
    );
    assert_eq!(
        ConformityLevel::classify_mad(BenfordTestKind::FirstDigit, 0.0120001),
        ConformityLevel::MarginallyAcceptable
    );
    assert_eq!(
        ConformityLevel::classify_mad(BenfordTestKind::FirstDigit, 0.0150001),
        ConformityLevel::Nonconformity
    );

    assert_eq!(
        ConformityLevel::classify_mad(BenfordTestKind::SecondDigit, 0.0080),
        ConformityLevel::Close
    );
    assert_eq!(
        ConformityLevel::classify_mad(BenfordTestKind::SecondDigit, 0.0100),
        ConformityLevel::Acceptable
    );
    assert_eq!(
        ConformityLevel::classify_mad(BenfordTestKind::SecondDigit, 0.0120),
        ConformityLevel::MarginallyAcceptable
    );
    assert_eq!(
        ConformityLevel::classify_mad(BenfordTestKind::SecondDigit, 0.0121),
        ConformityLevel::Nonconformity
    );

    assert_eq!(
        ConformityLevel::classify_mad(BenfordTestKind::FirstTwoDigits, 0.0012),
        ConformityLevel::Close
    );
    assert_eq!(
        ConformityLevel::classify_mad(BenfordTestKind::FirstTwoDigits, 0.0018),
        ConformityLevel::Acceptable
    );
    assert_eq!(
        ConformityLevel::classify_mad(BenfordTestKind::FirstTwoDigits, 0.0022),
        ConformityLevel::MarginallyAcceptable
    );
    assert_eq!(
        ConformityLevel::classify_mad(BenfordTestKind::FirstTwoDigits, 0.0023),
        ConformityLevel::Nonconformity
    );
}

#[test]
fn analytical_mantissa_arc_closed_form() {
    // 4-fold symmetric mantissas: {0.0, 0.25, 0.50, 0.75} -> exact zero vector sum!
    let balanced = [
        10.0_f64.powf(0.0),
        10.0_f64.powf(0.25),
        10.0_f64.powf(0.50),
        10.0_f64.powf(0.75),
    ];
    let arc_bal = BenfordAnalyzer::mantissa_arc_test(&balanced, &BenfordConfig::default())
        .expect("balanced arc");
    assert_eq!(arc_bal.n_valid, 4);
    assert!(arc_bal.mean_cos.abs() < 1.0e-14);
    assert!(arc_bal.mean_sin.abs() < 1.0e-14);
    assert!(arc_bal.l2_stat < 1.0e-28);
    assert!((arc_bal.rayleigh_pvalue - 1.0).abs() < 1.0e-14);
    assert!((arc_bal.mean_mantissa - 0.375).abs() < 1.0e-14);
    assert!((arc_bal.order_of_magnitude - 0.75).abs() < 1.0e-14);

    // Identical mantissa spike across N=50 samples -> L2 = 1.0, p = exp(-50).
    let spike = vec![10.0_f64.powf(0.25); 50];
    let arc_spike =
        BenfordAnalyzer::mantissa_arc_test(&spike, &BenfordConfig::default()).expect("spike arc");
    assert!((arc_spike.l2_stat - 1.0).abs() < 1.0e-14);
    assert!((arc_spike.rayleigh_pvalue - (-50.0_f64).exp()).abs() < 1.0e-22);
    assert_eq!(arc_spike.order_of_magnitude, 0.0);
}

#[test]
fn analytical_structuring_overlapping_windows_union_and_intensity() {
    // 5 near-CTR deposits into HUB at t = 0, 10_000, 20_000, 80_000, 95_000 with window=86_400.
    // Window [0, 80_000] covers edges 0,1,2,3 (4 edges, 4 CPs).
    // Window [10_000, 95_000] covers edges 1,2,3,4 (4 edges, 4 CPs, higher amounts).
    // Union of qualifying windows covers all 5 edges!
    let mut b = TransactionGraphBuilder::new();
    b.add_transaction("M1", "HUB", 8_500.0, 0).expect("t");
    b.add_transaction("M2", "HUB", 9_000.0, 10_000).expect("t");
    b.add_transaction("M3", "HUB", 9_200.0, 20_000).expect("t");
    b.add_transaction("M4", "HUB", 9_400.0, 80_000).expect("t");
    b.add_transaction("M5", "HUB", 9_900.0, 95_000).expect("t");
    let g = b.build().expect("g");

    let rep = StructuringDetector::detect(&g, &StructuringConfig::default()).expect("detect");
    assert_eq!(rep.fan_in_alerts.len(), 1);
    let fi = &rep.fan_in_alerts[0];
    assert_eq!(fi.window_start, 10_000);
    assert_eq!(fi.window_end, 95_000);
    assert_eq!(fi.tx_count, 4);
    assert_eq!(fi.distinct_counterparties, 4);
    assert_eq!(fi.total_qualifying_edges, 5);

    let total_amt = 9_000.0 + 9_200.0 + 9_400.0 + 9_900.0;
    let mean_pi = (0.50 + 0.60 + 0.70 + 0.95) / 4.0;
    let expected_sigma = (total_amt / 10_000.0) * (0.5 + 0.5 * mean_pi) * 1.0;
    assert!((fi.total_amount - total_amt).abs() < 1.0e-12);
    assert!((fi.intensity_score - expected_sigma).abs() < 1.0e-12);
}

#[test]
fn analytical_motifs_k5_cycles_and_layered_dag_counts() {
    // Complete directed graph K_5:
    // L=2: C(5,2) = 10
    // L=3: C(5,3) * 2! = 20
    // L=4: C(5,4) * 3! = 30
    // Total <= 4 = 60 cycles.
    let mut k5_edges = Vec::new();
    let mut ts = 1_i64;
    for u in 0..5 {
        for v in 0..5 {
            if u != v {
                k5_edges.push(IndexedTransaction {
                    src: u,
                    dst: v,
                    amount: 10_000.0,
                    timestamp: ts,
                });
                ts += 1;
            }
        }
    }
    let k5 = TransactionGraph::from_indexed_edges(5, &k5_edges, GraphBuildOptions::default())
        .expect("k5");
    let cyc = MotifDetector::detect_cycles(
        &k5,
        &CycleConfig {
            mode: CycleMode::TopologicalSimple,
            min_length: 2,
            max_length: 4,
            ..CycleConfig::default()
        },
    )
    .expect("k5 cycles");
    assert!(!cyc.truncated);
    assert_eq!(cyc.total_cycles, 60);
    assert_eq!(cyc.count_by_length, vec![(2, 10), (3, 20), (4, 30)]);

    // 4-layer feed-forward multipartite DAG:
    // Layer 0 (0) -> Layer 1 (1, 2) -> Layer 2 (3, 4) -> Layer 3 (5)
    // Total distinct 3-hop paths = 1 * 2 * 2 * 1 = 4 chains!
    let dag_edges = [
        IndexedTransaction {
            src: 0,
            dst: 1,
            amount: 50_000.0,
            timestamp: 100,
        },
        IndexedTransaction {
            src: 0,
            dst: 2,
            amount: 50_000.0,
            timestamp: 100,
        },
        IndexedTransaction {
            src: 1,
            dst: 3,
            amount: 47_500.0,
            timestamp: 200,
        },
        IndexedTransaction {
            src: 1,
            dst: 4,
            amount: 47_500.0,
            timestamp: 200,
        },
        IndexedTransaction {
            src: 2,
            dst: 3,
            amount: 47_500.0,
            timestamp: 200,
        },
        IndexedTransaction {
            src: 2,
            dst: 4,
            amount: 47_500.0,
            timestamp: 200,
        },
        IndexedTransaction {
            src: 3,
            dst: 5,
            amount: 45_000.0,
            timestamp: 300,
        },
        IndexedTransaction {
            src: 4,
            dst: 5,
            amount: 45_000.0,
            timestamp: 300,
        },
    ];
    let dag = TransactionGraph::from_indexed_edges(6, &dag_edges, GraphBuildOptions::default())
        .expect("dag");
    let lay = MotifDetector::detect_layering_chains(
        &dag,
        &LayeringConfig {
            min_hops: 3,
            max_hops: 5,
            min_initial_amount: 40_000.0,
            ..LayeringConfig::default()
        },
    )
    .expect("dag layering");
    assert_eq!(lay.total_chains, 4);
    assert_eq!(lay.count_by_hops, vec![(3, 4), (4, 0), (5, 0)]);
    assert_eq!(lay.origin_counts[0], 4);
    assert_eq!(lay.intermediary_counts[1], 2);
    assert_eq!(lay.intermediary_counts[2], 2);
    assert_eq!(lay.intermediary_counts[3], 2);
    assert_eq!(lay.intermediary_counts[4], 2);
    assert_eq!(lay.terminal_counts[5], 4);
}

#[test]
fn analytical_iforest_exact_bst_path_and_score_identity() {
    // Verify c(n) exact values for n = 1..=5 in both modes.
    assert_eq!(bst_average_path_length(1, true), 0.0);
    assert_eq!(bst_average_path_length(2, true), 1.0);
    // Exact c(3) = 2*(1 + 1/2) - 2*2/3 = 3 - 4/3 = 5/3.
    assert!((bst_average_path_length(3, true) - (5.0 / 3.0)).abs() < 1.0e-15);
    // Euler-Mascheroni c(256) = 2*(ln(255) + gamma) - 2*255/256.
    let expected_c256 =
        2.0 * (255.0_f64.ln() + std::f64::consts::EULER_GAMMA) - 2.0 * 255.0 / 256.0;
    assert!((bst_average_path_length(256, false) - expected_c256).abs() < 1.0e-14);

    // 2-row dataset: psi = 2, max_depth = 1 -> every tree splits the 2 distinct points at depth 1
    // into two leaves of size 1 => h_t(x) = 1 + c(1) = 1.0, c(2) = 1.0 => score = 2^(-1) = 0.5!
    let fm = FeatureMatrix::new(vec![0.0, 10.0], 2, 1, vec!["x".to_string()]).expect("fm");
    let forest = IsolationForest::fit(
        &fm,
        IForestConfig {
            num_trees: 32,
            subsample_size: 2,
            num_threads: 1,
            ..IForestConfig::default()
        },
    )
    .expect("fit");
    let rep = forest.score_matrix(&fm).expect("score");
    assert_eq!(rep.c_psi, 1.0);
    for i in 0..2 {
        assert!((rep.mean_path_lengths[i] - 1.0).abs() < 1.0e-14);
        assert!((rep.scores[i] - 0.5).abs() < 1.0e-14);
    }
}

#[test]
fn analytical_special_functions_and_5x5_linear_solve() {
    // Factorials via ln_gamma(n+1) = ln(n!)
    let mut fact = 1.0_f64;
    for n in 1..=12_usize {
        fact *= n as f64;
        let lg = ln_gamma((n + 1) as f64).expect("lg");
        assert!((lg - fact.ln()).abs() < 1.0e-13);
    }

    // Standard normal symmetry: Phi(-z) + Phi(z) = 1.
    for &z in &[0.0, 0.5, 1.96, 3.5, 6.0] {
        let sum = normal_cdf(z).expect("c+") + normal_cdf(-z).expect("c-");
        assert!((sum - 1.0).abs() < 1.0e-14);
    }

    // 5x5 diagonally dominant system with exact known solution x = [1, -2, 3, -4, 5].
    let a = [
        10.0, 1.0, 0.5, -1.0, 0.0, //
        1.0, 12.0, -2.0, 0.0, 1.0, //
        0.5, -2.0, 15.0, 1.5, -0.5, //
        -1.0, 0.0, 1.5, 11.0, 2.0, //
        0.0, 1.0, -0.5, 2.0, 9.0,
    ];
    let x_true = [1.0, -2.0, 3.0, -4.0, 5.0];
    let mut b = [0.0_f64; 5];
    for r in 0..5 {
        b[r] = dot_neumaier(&a[r * 5..(r + 1) * 5], &x_true).expect("dot");
    }
    let x_hat = lu_solve(&a, &b, 5).expect("lu 5x5");
    assert!(linf_distance(&x_hat, &x_true).expect("linf") < 1.0e-14);
}

// ============================================================================
// Category B: Finite-Difference Verification of Analytical Derivatives
// ============================================================================

#[test]
fn finite_difference_normal_cdf_and_erf_derivatives() {
    let h = 1.0e-6_f64;
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    let two_over_sqrt_pi = 2.0 / std::f64::consts::PI.sqrt();

    for &x in &[-3.5, -1.96, -0.5, 0.0, 0.75, 1.96, 3.2] {
        // d/dx Phi(x) = normal_pdf(x)
        let num_deriv_cdf =
            (normal_cdf(x + h).expect("c+") - normal_cdf(x - h).expect("c-")) / (2.0 * h);
        let exact_pdf = inv_sqrt_2pi * (-0.5 * x * x).exp();
        assert!(
            (num_deriv_cdf - exact_pdf).abs() < 1.0e-9,
            "normal_cdf deriv at x={x}: fd={num_deriv_cdf} exact={exact_pdf}"
        );

        // d/dx erf(x) = (2 / sqrt(pi)) * exp(-x^2)
        let num_deriv_erf = (erf(x + h).expect("e+") - erf(x - h).expect("e-")) / (2.0 * h);
        let exact_erf_deriv = two_over_sqrt_pi * (-x * x).exp();
        assert!(
            (num_deriv_erf - exact_erf_deriv).abs() < 1.0e-9,
            "erf deriv at x={x}: fd={num_deriv_erf} exact={exact_erf_deriv}"
        );

        // d/dx erfc(x) = -(2 / sqrt(pi)) * exp(-x^2)
        let num_deriv_erfc = (erfc(x + h).expect("ec+") - erfc(x - h).expect("ec-")) / (2.0 * h);
        assert!((num_deriv_erfc + exact_erf_deriv).abs() < 1.0e-9);
    }
}

#[test]
fn finite_difference_chi2_cdf_matches_exact_pdf() {
    let h = 1.0e-6_f64;
    let test_points: &[(usize, f64)] = &[
        (1, 0.5),
        (2, 1.5),
        (8, 5.0),
        (8, 15.5),
        (9, 9.0),
        (89, 89.0),
        (89, 112.0),
    ];
    for &(df, x) in test_points {
        let num_pdf =
            (chi2_cdf(x + h, df).expect("c+") - chi2_cdf(x - h, df).expect("c-")) / (2.0 * h);
        let k2 = 0.5 * (df as f64);
        let log_pdf =
            (k2 - 1.0) * x.ln() - 0.5 * x - k2 * std::f64::consts::LN_2 - ln_gamma(k2).expect("lg");
        let exact_pdf = log_pdf.exp();
        assert!(
            (num_pdf - exact_pdf).abs() < 1.0e-9,
            "chi2(df={df}, x={x}): fd={num_pdf} exact={exact_pdf}"
        );
    }
}

#[test]
fn finite_difference_regularized_gamma_p_and_q_derivatives() {
    let h = 1.0e-6_f64;
    // Test across both power-series regime (x < a + 1) and continued-fraction regime (x >= a + 1).
    let cases = [
        (0.5, 0.4),
        (0.5, 2.5),
        (4.5, 3.0),
        (4.5, 8.0),
        (44.5, 40.0),
        (44.5, 55.0),
    ];
    for (a, x) in cases {
        let dp = (regularized_gamma_p(a, x + h).expect("p+")
            - regularized_gamma_p(a, x - h).expect("p-"))
            / (2.0 * h);
        let dq = (regularized_gamma_q(a, x + h).expect("q+")
            - regularized_gamma_q(a, x - h).expect("q-"))
            / (2.0 * h);
        let exact = ((a - 1.0) * x.ln() - x - ln_gamma(a).expect("lg")).exp();
        assert!(
            (dp - exact).abs() < 1.0e-9,
            "dP/dx(a={a}, x={x}): fd={dp} exact={exact}"
        );
        let neg_exact = -exact;
        assert!(
            (dq + exact).abs() < 1.0e-9,
            "dQ/dx(a={a}, x={x}): fd={dq} exact={neg_exact}"
        );
    }
}

#[test]
fn finite_difference_iforest_score_first_and_second_derivatives() {
    let c_psi = bst_average_path_length(256, false);
    let score_fn = |mean_h: f64| (-mean_h / c_psi).exp2();
    let h_grad = 1.0e-6_f64;
    // Optimal central second-difference step in IEEE-754 f64 is ~eps^(1/4) ~ 1e-4
    // to avoid catastrophic cancellation of O(eps / h^2).
    let h_hess = 1.0e-4_f64;
    let k = -std::f64::consts::LN_2 / c_psi;

    for &mean_h in &[1.5, 5.0, c_psi, 12.0] {
        let s = score_fn(mean_h);
        let fd_grad = (score_fn(mean_h + h_grad) - score_fn(mean_h - h_grad)) / (2.0 * h_grad);
        let fd_hess =
            (score_fn(mean_h + h_hess) - 2.0 * s + score_fn(mean_h - h_hess)) / (h_hess * h_hess);
        let exact_grad = k * s;
        let exact_hess = k * k * s;
        assert!((fd_grad - exact_grad).abs() < 1.0e-10);
        assert!((fd_hess - exact_hess).abs() < 1.0e-7);
    }
}

// ============================================================================
// Category C: Monte Carlo Unbiasedness & Confidence-Interval Coverage Tests
// ============================================================================

#[test]
fn monte_carlo_welford_unbiasedness_and_ci_coverage() {
    let mut rng = Xoshiro256PlusPlus::from_seed(2026_0501);
    let mu_true = 12.5_f64;
    let sigma_true = 3.0_f64;
    let var_true = sigma_true * sigma_true;
    let n = 40_usize;
    let reps = 600_usize;
    let z_95 = normal_inv_cdf(0.975).expect("z95");

    let mut mean_acc = WelfordStats::new();
    let mut var_acc = WelfordStats::new();
    let mut covered = 0_usize;

    for _ in 0..reps {
        let mut ws = WelfordStats::new();
        for _ in 0..n {
            let x = rng.next_normal(mu_true, sigma_true).expect("norm");
            ws.push(x).expect("push");
        }
        let m = ws.mean().expect("mean");
        let v = ws.variance_sample().expect("var");
        let se = (v / (n as f64)).sqrt();
        mean_acc.push(m).expect("m");
        var_acc.push(v).expect("v");
        if (m - z_95 * se) <= mu_true && mu_true <= (m + z_95 * se) {
            covered += 1;
        }
    }

    let emp_mean = mean_acc.mean().expect("emp_mean");
    let emp_var = var_acc.mean().expect("emp_var");
    let coverage = (covered as f64) / (reps as f64);

    assert!(
        (emp_mean - mu_true).abs() < 0.08,
        "mean bias too large: {emp_mean} vs {mu_true}"
    );
    assert!(
        (emp_var - var_true).abs() < 0.35,
        "variance bias too large: {emp_var} vs {var_true}"
    );
    assert!(
        (0.91..=0.98).contains(&coverage),
        "95% CI coverage out of range: {coverage}"
    );
}

#[test]
fn monte_carlo_benford_dgp_type1_error_and_chi2_expectation() {
    let mut rng = Xoshiro256PlusPlus::from_seed(2026_0502);
    let reps = 200_usize;
    let n = 2_000_usize;
    let mut chi2_ws = WelfordStats::new();
    let mut d1_rejections = 0_usize;
    let mut arc_rejections = 0_usize;

    let mut sample = vec![0.0_f64; n];
    for _ in 0..reps {
        for slot in &mut sample {
            *slot = 10.0_f64.powf(5.0 * rng.next_f64());
        }
        let rep =
            BenfordAnalyzer::analyze_suite_with_threads(&sample, &BenfordConfig::default(), 1)
                .expect("benford");
        chi2_ws.push(rep.first_digit.chi2_stat).expect("push");
        if rep.first_digit.chi2_pvalue < 0.05 {
            d1_rejections += 1;
        }
        if rep.mantissa_arc.rayleigh_pvalue < 0.05 {
            arc_rejections += 1;
        }
    }

    let mean_chi2 = chi2_ws.mean().expect("mean chi2");
    let d1_rate = (d1_rejections as f64) / (reps as f64);
    let arc_rate = (arc_rejections as f64) / (reps as f64);

    // E[chi2_8] = 8.0
    assert!(
        (mean_chi2 - 8.0).abs() < 0.8,
        "expected mean chi2 ~ 8.0, got {mean_chi2}"
    );
    assert!(
        (0.015..=0.105).contains(&d1_rate),
        "D1 empirical Type I error out of bounds: {d1_rate}"
    );
    assert!(
        (0.015..=0.105).contains(&arc_rate),
        "Mantissa Arc empirical Type I error out of bounds: {arc_rate}"
    );
}

#[test]
fn monte_carlo_rng_distributional_moments_unbiasedness() {
    let mut rng = Xoshiro256PlusPlus::from_seed(2026_0503);
    let n = 20_000_usize;

    // Beta(2, 5): mean = 2/7, var = 10 / (49 * 8) = 5/196.
    let mut beta_ws = WelfordStats::new();
    // Student-t(df=6): mean = 0, var = 6 / (6 - 2) = 1.5.
    let mut t_ws = WelfordStats::new();
    // Dirichlet([2, 3, 5]): means = [0.2, 0.3, 0.5].
    let mut dir_ws = [
        WelfordStats::new(),
        WelfordStats::new(),
        WelfordStats::new(),
    ];

    for _ in 0..n {
        beta_ws
            .push(rng.next_beta(2.0, 5.0).expect("beta"))
            .expect("push");
        t_ws.push(rng.next_student_t(6.0).expect("t"))
            .expect("push");
        let d = rng.next_dirichlet(&[2.0, 3.0, 5.0]).expect("dir");
        for i in 0..3 {
            dir_ws[i].push(d[i]).expect("push");
        }
    }

    assert!((beta_ws.mean().expect("m") - (2.0 / 7.0)).abs() < 0.01);
    assert!((beta_ws.variance_sample().expect("v") - (5.0 / 196.0)).abs() < 0.005);
    assert!(t_ws.mean().expect("m").abs() < 0.04);
    assert!((t_ws.variance_sample().expect("v") - 1.5).abs() < 0.08);
    assert!((dir_ws[0].mean().expect("d0") - 0.2).abs() < 0.01);
    assert!((dir_ws[1].mean().expect("d1") - 0.3).abs() < 0.01);
    assert!((dir_ws[2].mean().expect("d2") - 0.5).abs() < 0.01);
}

#[test]
fn monte_carlo_iforest_outlier_auc_and_separation() {
    for seed in 1..=12_u64 {
        let mut rng = Xoshiro256PlusPlus::from_seed(10_000 + seed);
        let n_in = 300_usize;
        let n_out = 8_usize;
        let p = 3_usize;
        let mut data = Vec::with_capacity((n_in + n_out) * p);
        for _ in 0..n_in {
            for _ in 0..p {
                data.push(rng.next_standard_normal());
            }
        }
        for _ in 0..n_out {
            for _ in 0..p {
                data.push(6.0 + 0.4 * rng.next_standard_normal());
            }
        }
        let fm = FeatureMatrix::new(data, n_in + n_out, p, Vec::new()).expect("fm");
        let forest = IsolationForest::fit(
            &fm,
            IForestConfig {
                num_trees: 100,
                subsample_size: 128,
                seed: 500 + seed,
                num_threads: 2,
                ..IForestConfig::default()
            },
        )
        .expect("fit");
        let rep = forest.score_matrix(&fm).expect("score");

        let min_out = rep.scores[n_in..]
            .iter()
            .copied()
            .min_by(f64::total_cmp)
            .expect("min out");
        let mean_in: f64 = rep.scores[..n_in].iter().sum::<f64>() / (n_in as f64);
        assert!(min_out > 0.60, "seed {seed}: min_out={min_out}");
        assert!(mean_in < 0.50, "seed {seed}: mean_in={mean_in}");

        // Exact pairwise ROC AUC.
        let mut wins = 0.0_f64;
        for &so in &rep.scores[n_in..] {
            for &si in &rep.scores[..n_in] {
                if so > si {
                    wins += 1.0;
                } else if (so - si).abs() == 0.0 {
                    wins += 0.5;
                }
            }
        }
        let auc = wins / ((n_in * n_out) as f64);
        assert!(auc > 0.99, "seed {seed}: auc={auc}");
    }
}

// ============================================================================
// Category D: Numerical Invariance Tests (Scaling, Permutation, Threading)
// ============================================================================

#[test]
fn invariance_pagerank_and_ppr_edge_weight_positive_scaling() {
    let base_edges = vec![
        IndexedTransaction {
            src: 0,
            dst: 1,
            amount: 120.5,
            timestamp: 10,
        },
        IndexedTransaction {
            src: 0,
            dst: 2,
            amount: 45.25,
            timestamp: 20,
        },
        IndexedTransaction {
            src: 1,
            dst: 3,
            amount: 88.0,
            timestamp: 30,
        },
        IndexedTransaction {
            src: 2,
            dst: 0,
            amount: 210.0,
            timestamp: 40,
        },
        IndexedTransaction {
            src: 3,
            dst: 1,
            amount: 19.75,
            timestamp: 50,
        },
        IndexedTransaction {
            src: 3,
            dst: 4,
            amount: 60.25,
            timestamp: 60,
        },
    ];
    let g_base = TransactionGraph::from_indexed_edges(5, &base_edges, GraphBuildOptions::default())
        .expect("base");
    let cfg = PageRankConfig::default();
    let pr_base = PageRankSolver::pagerank(&g_base, &cfg).expect("pr base");
    let seeds = [
        PprSeed {
            vertex: 0,
            weight: 2.0,
        },
        PprSeed {
            vertex: 3,
            weight: 1.0,
        },
    ];
    let ppr_base = PageRankSolver::personalized_pagerank(&g_base, &seeds, &cfg).expect("ppr base");

    for &scale in &[1.0e-6, 3.7, 1.0e6] {
        let scaled_edges: Vec<IndexedTransaction> = base_edges
            .iter()
            .map(|e| IndexedTransaction {
                amount: e.amount * scale,
                ..*e
            })
            .collect();
        let g_scaled =
            TransactionGraph::from_indexed_edges(5, &scaled_edges, GraphBuildOptions::default())
                .expect("scaled");
        let pr_scaled = PageRankSolver::pagerank(&g_scaled, &cfg).expect("pr scaled");
        let ppr_scaled =
            PageRankSolver::personalized_pagerank(&g_scaled, &seeds, &cfg).expect("ppr scaled");
        assert!(linf_distance(&pr_base.scores, &pr_scaled.scores).expect("linf") < 1.0e-13);
        assert!(linf_distance(&ppr_base.scores, &ppr_scaled.scores).expect("linf") < 1.0e-13);
    }
}

#[test]
fn invariance_benford_power_of_ten_scaling_and_order_permutation() {
    let mut rng = Xoshiro256PlusPlus::from_seed(98765);
    let base: Vec<f64> = (0..5_000)
        .map(|_| 10.0_f64.powf(1.0 + 4.0 * rng.next_f64()))
        .collect();
    let rep_base = BenfordAnalyzer::analyze_suite_with_threads(&base, &BenfordConfig::default(), 1)
        .expect("base");

    // Power-of-10 scaling invariance (10^-4, 10^5).
    for &factor in &[1.0e-4, 1.0e5] {
        let scaled: Vec<f64> = base.iter().map(|&x| x * factor).collect();
        let rep_scaled =
            BenfordAnalyzer::analyze_suite_with_threads(&scaled, &BenfordConfig::default(), 1)
                .expect("scaled");
        assert_eq!(rep_base.first_digit.digits, rep_scaled.first_digit.digits);
        assert_eq!(rep_base.second_digit.digits, rep_scaled.second_digit.digits);
        assert_eq!(
            rep_base.first_two_digits.digits,
            rep_scaled.first_two_digits.digits
        );
        assert!(
            (rep_base.first_digit.chi2_stat - rep_scaled.first_digit.chi2_stat).abs() < 1.0e-14
        );
        assert!((rep_base.mantissa_arc.l2_stat - rep_scaled.mantissa_arc.l2_stat).abs() < 1.0e-12);
    }

    // Order permutation invariance.
    let mut shuffled = base;
    for i in (1..shuffled.len()).rev() {
        let j = rng.gen_range_usize(i + 1).expect("swap");
        shuffled.swap(i, j);
    }
    let rep_shuf =
        BenfordAnalyzer::analyze_suite_with_threads(&shuffled, &BenfordConfig::default(), 1)
            .expect("shuffled");
    assert_eq!(rep_base.first_digit.digits, rep_shuf.first_digit.digits);
    assert!((rep_base.first_digit.chi2_stat - rep_shuf.first_digit.chi2_stat).abs() < 1.0e-14);
    assert!((rep_base.mantissa_arc.l2_stat - rep_shuf.mantissa_arc.l2_stat).abs() < 1.0e-14);
}

#[test]
fn invariance_transaction_row_permutation_across_all_graph_estimators() {
    let mut edges = vec![
        // Fan-in ring to vertex 0
        IndexedTransaction {
            src: 10,
            dst: 0,
            amount: 9_200.0,
            timestamp: 1_000,
        },
        IndexedTransaction {
            src: 11,
            dst: 0,
            amount: 9_400.0,
            timestamp: 2_000,
        },
        IndexedTransaction {
            src: 12,
            dst: 0,
            amount: 9_600.0,
            timestamp: 3_000,
        },
        // Cycle 1->2->3->1
        IndexedTransaction {
            src: 1,
            dst: 2,
            amount: 25_000.0,
            timestamp: 5_000,
        },
        IndexedTransaction {
            src: 2,
            dst: 3,
            amount: 24_000.0,
            timestamp: 6_000,
        },
        IndexedTransaction {
            src: 3,
            dst: 1,
            amount: 23_000.0,
            timestamp: 7_000,
        },
        // Layering 4->5->6->7
        IndexedTransaction {
            src: 4,
            dst: 5,
            amount: 40_000.0,
            timestamp: 10_000,
        },
        IndexedTransaction {
            src: 5,
            dst: 6,
            amount: 38_000.0,
            timestamp: 11_000,
        },
        IndexedTransaction {
            src: 6,
            dst: 7,
            amount: 36_100.0,
            timestamp: 12_000,
        },
    ];
    let mut rng = Xoshiro256PlusPlus::from_seed(424242);
    for t in 0..300_i64 {
        let s = rng.gen_range_usize(20).expect("s");
        let mut d = rng.gen_range_usize(20).expect("d");
        if d == s {
            d = (d + 1) % 20;
        }
        edges.push(IndexedTransaction {
            src: s,
            dst: d,
            amount: 100.0 + 4_000.0 * rng.next_f64(),
            timestamp: 20_000 + t * 60,
        });
    }

    let mut permuted = edges.clone();
    for i in (1..permuted.len()).rev() {
        let j = rng.gen_range_usize(i + 1).expect("swap");
        permuted.swap(i, j);
    }

    let g1 =
        TransactionGraph::from_indexed_edges(20, &edges, GraphBuildOptions::default()).expect("g1");
    let g2 = TransactionGraph::from_indexed_edges(20, &permuted, GraphBuildOptions::default())
        .expect("g2");

    let s1 = StructuringDetector::detect(&g1, &StructuringConfig::default()).expect("s1");
    let s2 = StructuringDetector::detect(&g2, &StructuringConfig::default()).expect("s2");
    assert_eq!(s1.fan_in_alerts.len(), s2.fan_in_alerts.len());
    assert_eq!(s1.fan_out_alerts.len(), s2.fan_out_alerts.len());
    assert_eq!(s1.fan_in_edge_counts, s2.fan_in_edge_counts);
    for (a, b) in s1.fan_in_alerts.iter().zip(s2.fan_in_alerts.iter()) {
        assert_eq!(a.vertex, b.vertex);
        assert!((a.intensity_score - b.intensity_score).abs() < 1.0e-14);
    }

    let cyc1 = MotifDetector::detect_cycles(&g1, &CycleConfig::default()).expect("c1");
    let cyc2 = MotifDetector::detect_cycles(&g2, &CycleConfig::default()).expect("c2");
    assert_eq!(cyc1.total_cycles, cyc2.total_cycles);
    assert_eq!(cyc1.count_by_length, cyc2.count_by_length);

    let lay1 = MotifDetector::detect_layering_chains(&g1, &LayeringConfig::default()).expect("l1");
    let lay2 = MotifDetector::detect_layering_chains(&g2, &LayeringConfig::default()).expect("l2");
    assert_eq!(lay1.total_chains, lay2.total_chains);
    assert_eq!(lay1.count_by_hops, lay2.count_by_hops);

    let pr1 = PageRankSolver::pagerank(&g1, &PageRankConfig::default()).expect("pr1");
    let pr2 = PageRankSolver::pagerank(&g2, &PageRankConfig::default()).expect("pr2");
    assert!(linf_distance(&pr1.scores, &pr2.scores).expect("linf") < 1.0e-13);

    let seeds = [PprSeed {
        vertex: 0,
        weight: 1.0,
    }];
    let ppr1 = PageRankSolver::personalized_pagerank(&g1, &seeds, &PageRankConfig::default())
        .expect("ppr1");
    let ppr2 = PageRankSolver::personalized_pagerank(&g2, &seeds, &PageRankConfig::default())
        .expect("ppr2");
    assert!(linf_distance(&ppr1.scores, &ppr2.scores).expect("linf") < 1.0e-13);
}

#[test]
fn invariance_vertex_relabeling_isomorphism() {
    let n = 12_usize;
    let edges = vec![
        IndexedTransaction {
            src: 0,
            dst: 1,
            amount: 9_100.0,
            timestamp: 10,
        },
        IndexedTransaction {
            src: 2,
            dst: 1,
            amount: 9_300.0,
            timestamp: 20,
        },
        IndexedTransaction {
            src: 3,
            dst: 1,
            amount: 9_500.0,
            timestamp: 30,
        },
        IndexedTransaction {
            src: 1,
            dst: 4,
            amount: 25_000.0,
            timestamp: 100,
        },
        IndexedTransaction {
            src: 4,
            dst: 5,
            amount: 24_000.0,
            timestamp: 200,
        },
        IndexedTransaction {
            src: 5,
            dst: 1,
            amount: 23_000.0,
            timestamp: 300,
        },
        IndexedTransaction {
            src: 6,
            dst: 7,
            amount: 50_000.0,
            timestamp: 400,
        },
        IndexedTransaction {
            src: 7,
            dst: 8,
            amount: 48_000.0,
            timestamp: 500,
        },
        IndexedTransaction {
            src: 8,
            dst: 9,
            amount: 46_000.0,
            timestamp: 600,
        },
        IndexedTransaction {
            src: 9,
            dst: 10,
            amount: 44_000.0,
            timestamp: 700,
        },
        IndexedTransaction {
            src: 10,
            dst: 11,
            amount: 1_500.0,
            timestamp: 800,
        },
    ];
    // Non-trivial vertex permutation pi: [7, 11, 0, 4, 9, 2, 10, 5, 1, 8, 3, 6]
    let perm = [7_usize, 11, 0, 4, 9, 2, 10, 5, 1, 8, 3, 6];
    let perm_edges: Vec<IndexedTransaction> = edges
        .iter()
        .map(|e| IndexedTransaction {
            src: perm[e.src],
            dst: perm[e.dst],
            ..*e
        })
        .collect();

    let g1 =
        TransactionGraph::from_indexed_edges(n, &edges, GraphBuildOptions::default()).expect("g1");
    let g2 = TransactionGraph::from_indexed_edges(n, &perm_edges, GraphBuildOptions::default())
        .expect("g2");

    let pr1 = PageRankSolver::pagerank(&g1, &PageRankConfig::default()).expect("pr1");
    let pr2 = PageRankSolver::pagerank(&g2, &PageRankConfig::default()).expect("pr2");
    let ppr1 = PageRankSolver::personalized_pagerank(
        &g1,
        &[PprSeed {
            vertex: 1,
            weight: 1.0,
        }],
        &PageRankConfig::default(),
    )
    .expect("ppr1");
    let ppr2 = PageRankSolver::personalized_pagerank(
        &g2,
        &[PprSeed {
            vertex: perm[1],
            weight: 1.0,
        }],
        &PageRankConfig::default(),
    )
    .expect("ppr2");

    for u in 0..n {
        assert!((pr1.scores[u] - pr2.scores[perm[u]]).abs() < 1.0e-13);
        assert!((ppr1.scores[u] - ppr2.scores[perm[u]]).abs() < 1.0e-13);
    }

    let cyc1 = MotifDetector::detect_cycles(&g1, &CycleConfig::default()).expect("c1");
    let cyc2 = MotifDetector::detect_cycles(&g2, &CycleConfig::default()).expect("c2");
    assert_eq!(cyc1.total_cycles, cyc2.total_cycles);
    assert_eq!(cyc1.count_by_length, cyc2.count_by_length);

    let lay1 = MotifDetector::detect_layering_chains(&g1, &LayeringConfig::default()).expect("l1");
    let lay2 = MotifDetector::detect_layering_chains(&g2, &LayeringConfig::default()).expect("l2");
    assert_eq!(lay1.total_chains, lay2.total_chains);
    assert_eq!(lay1.count_by_hops, lay2.count_by_hops);

    let s1 = StructuringDetector::detect(&g1, &StructuringConfig::default()).expect("s1");
    let s2 = StructuringDetector::detect(&g2, &StructuringConfig::default()).expect("s2");
    assert_eq!(s1.fan_in_alerts[0].tx_count, s2.fan_in_alerts[0].tx_count);
    assert_eq!(perm[s1.fan_in_alerts[0].vertex], s2.fan_in_alerts[0].vertex);
}

#[test]
fn invariance_multithread_1_2_4_8_bit_identical_determinism() {
    let n = 4_500_usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(314159);
    let mut edges = Vec::with_capacity(20_000);
    for i in 0..20_000_usize {
        let src = rng.gen_range_usize(n).expect("s");
        let mut dst = rng.gen_range_usize(n).expect("d");
        if dst == src {
            dst = (dst + 1) % n;
        }
        edges.push(IndexedTransaction {
            src,
            dst,
            amount: 10.0_f64.powf(1.0 + 4.0 * rng.next_f64()),
            timestamp: 1_700_000_000 + ((i as i64) * 19) % (7 * 86_400),
        });
    }
    let g = TransactionGraph::from_indexed_edges(n, &edges, GraphBuildOptions::default())
        .expect("graph");

    let ben_ref =
        BenfordAnalyzer::analyze_suite_with_threads(g.all_amounts(), &BenfordConfig::default(), 1)
            .expect("ben1");
    let str_ref = StructuringDetector::detect_with_threads(&g, &StructuringConfig::default(), 1)
        .expect("str1");
    let cyc_ref = MotifDetector::detect_cycles_with_threads(
        &g,
        &CycleConfig {
            max_length: 3,
            ..CycleConfig::default()
        },
        1,
    )
    .expect("cyc1");
    let lay_ref =
        MotifDetector::detect_layering_chains_with_threads(&g, &LayeringConfig::default(), 1)
            .expect("lay1");
    let pr_ref = PageRankSolver::pagerank(
        &g,
        &PageRankConfig {
            num_threads: 1,
            ..PageRankConfig::default()
        },
    )
    .expect("pr1");
    let fm_ref = AccountFeatureBuilder::build_feature_matrix(
        &g,
        &[PprSeed {
            vertex: 0,
            weight: 1.0,
        }],
        &FeaturePipelineConfig {
            standardize: true,
            cycles: CycleConfig {
                max_length: 3,
                ..CycleConfig::default()
            },
            pagerank: PageRankConfig {
                num_threads: 1,
                ..PageRankConfig::default()
            },
            ..FeaturePipelineConfig::default()
        },
    )
    .expect("fm1");
    let if_ref = IsolationForest::fit(
        &fm_ref,
        IForestConfig {
            num_trees: 40,
            num_threads: 1,
            ..IForestConfig::default()
        },
    )
    .expect("if1");
    let rep_ref = if_ref.score_matrix(&fm_ref).expect("rep1");

    for threads in [2_usize, 4, 8] {
        assert_eq!(
            ben_ref,
            BenfordAnalyzer::analyze_suite_with_threads(
                g.all_amounts(),
                &BenfordConfig::default(),
                threads
            )
            .expect("ben")
        );
        assert_eq!(
            str_ref,
            StructuringDetector::detect_with_threads(&g, &StructuringConfig::default(), threads)
                .expect("str")
        );
        assert_eq!(
            cyc_ref,
            MotifDetector::detect_cycles_with_threads(
                &g,
                &CycleConfig {
                    max_length: 3,
                    ..CycleConfig::default()
                },
                threads
            )
            .expect("cyc")
        );
        assert_eq!(
            lay_ref,
            MotifDetector::detect_layering_chains_with_threads(
                &g,
                &LayeringConfig::default(),
                threads
            )
            .expect("lay")
        );
        assert_eq!(
            pr_ref.scores,
            PageRankSolver::pagerank(
                &g,
                &PageRankConfig {
                    num_threads: threads,
                    ..PageRankConfig::default()
                }
            )
            .expect("pr")
            .scores
        );
        let fm_t = AccountFeatureBuilder::build_feature_matrix(
            &g,
            &[PprSeed {
                vertex: 0,
                weight: 1.0,
            }],
            &FeaturePipelineConfig {
                standardize: true,
                cycles: CycleConfig {
                    max_length: 3,
                    ..CycleConfig::default()
                },
                pagerank: PageRankConfig {
                    num_threads: threads,
                    ..PageRankConfig::default()
                },
                ..FeaturePipelineConfig::default()
            },
        )
        .expect("fm_t");
        assert_eq!(fm_ref, fm_t);

        let if_t = IsolationForest::fit(
            &fm_t,
            IForestConfig {
                num_trees: 40,
                num_threads: threads,
                ..IForestConfig::default()
            },
        )
        .expect("if_t");
        assert_eq!(if_ref.trees(), if_t.trees());
        let rep_t = if_t.score_matrix(&fm_t).expect("rep_t");
        assert_eq!(rep_ref.scores, rep_t.scores);
    }
}

#[test]
fn invariance_iforest_uniform_feature_scaling() {
    let mut rng = Xoshiro256PlusPlus::from_seed(555);
    let mut data = Vec::with_capacity(300 * 3);
    for _ in 0..300 {
        for _ in 0..3 {
            data.push(rng.next_standard_normal());
        }
    }
    let scale = 1_000.0_f64;
    let scaled_data: Vec<f64> = data.iter().map(|&v| v * scale).collect();

    let fm1 = FeatureMatrix::new(data, 300, 3, Vec::new()).expect("fm1");
    let fm2 = FeatureMatrix::new(scaled_data, 300, 3, Vec::new()).expect("fm2");

    let cfg = IForestConfig {
        num_trees: 64,
        subsample_size: 128,
        seed: 9090,
        num_threads: 1,
        ..IForestConfig::default()
    };
    let f1 = IsolationForest::fit(&fm1, cfg).expect("f1");
    let f2 = IsolationForest::fit(&fm2, cfg).expect("f2");
    let r1 = f1.score_matrix(&fm1).expect("r1");
    let r2 = f2.score_matrix(&fm2).expect("r2");

    assert!(linf_distance(&r1.scores, &r2.scores).expect("linf") < 1.0e-12);
}

// ============================================================================
// Category E: Edge-Case & Robustness Tests (Zero Panics, Clean Err(...))
// ============================================================================

#[test]
fn robustness_nan_inf_rejection_across_all_apis() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        // Graph builder & indexed edges
        let mut b = TransactionGraphBuilder::new();
        assert!(matches!(
            b.add_transaction("A", "B", bad, 1),
            Err(AmlgraphError::NonFiniteValue { .. } | AmlgraphError::InvalidParameter { .. })
        ));
        assert!(TransactionGraph::from_indexed_edges(
            2,
            &[IndexedTransaction {
                src: 0,
                dst: 1,
                amount: bad,
                timestamp: 1
            }],
            GraphBuildOptions::default()
        )
        .is_err());

        // FeatureMatrix & IsolationForest
        assert!(matches!(
            FeatureMatrix::new(vec![1.0, bad, 3.0, 4.0], 2, 2, Vec::new()),
            Err(AmlgraphError::NonFiniteValue { .. })
        ));

        // Welford & log_sum_exp & lu_solve
        let mut ws = WelfordStats::new();
        assert!(matches!(
            ws.push(bad),
            Err(AmlgraphError::NonFiniteValue { .. })
        ));
        if bad.is_nan() {
            assert!(matches!(
                log_sum_exp(&[1.0, bad]),
                Err(AmlgraphError::NonFiniteValue { .. })
            ));
        }
        assert!(matches!(
            lu_solve(&[1.0, 0.0, 0.0, bad], &[1.0, 1.0], 2),
            Err(AmlgraphError::NonFiniteValue { .. })
        ));

        // Special functions & RNG
        assert!(ln_gamma(bad).is_err());
        assert!(regularized_gamma_p(1.0, bad).is_err());
        assert!(regularized_gamma_q(bad, 1.0).is_err());
        assert!(erf(bad).is_err());
        assert!(erfc(bad).is_err());
        assert!(normal_cdf(bad).is_err());
        assert!(normal_inv_cdf(bad).is_err());
        assert!(chi2_cdf(bad, 2).is_err());
        assert!(chi2_inv_cdf(bad, 2).is_err());
        assert!(normal_two_sided_pvalue(bad).is_err());

        let mut rng = Xoshiro256PlusPlus::from_seed(1);
        assert!(rng.gen_range_f64(0.0, bad).is_err());
        assert!(rng.next_normal(0.0, bad).is_err());
        assert!(rng.next_gamma(bad, 1.0).is_err());
        assert!(rng.next_student_t(bad).is_err());
    }

    // IsolationForest::score_row rejects NaN/Inf cleanly.
    let fm = FeatureMatrix::new(vec![0.0, 0.0, 1.0, 1.0], 2, 2, Vec::new()).expect("fm");
    let forest = IsolationForest::fit(&fm, IForestConfig::default()).expect("fit");
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            forest.score_row(&[0.5, bad]),
            Err(AmlgraphError::NonFiniteValue { .. })
        ));
    }

    // PPR rejects NaN/Inf seed weight.
    let g = TransactionGraph::from_indexed_edges(
        2,
        &[IndexedTransaction {
            src: 0,
            dst: 1,
            amount: 10.0,
            timestamp: 1,
        }],
        GraphBuildOptions::default(),
    )
    .expect("g");
    assert!(PageRankSolver::personalized_pagerank(
        &g,
        &[PprSeed {
            vertex: 0,
            weight: f64::NAN
        }],
        &PageRankConfig::default()
    )
    .is_err());
    assert!(PageRankSolver::personalized_pagerank(
        &g,
        &[PprSeed {
            vertex: 0,
            weight: f64::INFINITY
        }],
        &PageRankConfig::default()
    )
    .is_err());

    // Benford on all-non-finite slice returns InsufficientSampleSize (no panic).
    assert!(matches!(
        BenfordAnalyzer::analyze_suite(
            &[f64::NAN, f64::INFINITY, -10.0, 0.0],
            &BenfordConfig::default()
        ),
        Err(AmlgraphError::InsufficientSampleSize { .. })
    ));
}

#[test]
fn robustness_collinear_constant_and_ulpscale_feature_matrices() {
    // 1. All-identical feature matrix (rank 0): iForest must return finite scores without panic.
    let identical = FeatureMatrix::new(vec![42.0; 20 * 4], 20, 4, Vec::new()).expect("ident");
    let forest_id = IsolationForest::fit(&identical, IForestConfig::default()).expect("fit ident");
    let rep_id = forest_id.score_matrix(&identical).expect("score ident");
    assert!(rep_id
        .scores
        .iter()
        .all(|&s| s.is_finite() && s > 0.0 && s <= 1.0));

    // 2. Perfectly collinear features + constant columns: x1 = 2*x0, x2 = 5.0, x3 = -x0.
    let mut col_data = Vec::with_capacity(40 * 4);
    for i in 0..40_usize {
        let x0 = i as f64;
        col_data.extend_from_slice(&[x0, 2.0 * x0, 5.0, -x0]);
    }
    let collinear = FeatureMatrix::new(col_data, 40, 4, Vec::new()).expect("collinear");
    let forest_col =
        IsolationForest::fit(&collinear, IForestConfig::default()).expect("fit collinear");
    let rep_col = forest_col
        .score_matrix(&collinear)
        .expect("score collinear");
    assert!(rep_col
        .scores
        .iter()
        .all(|&s| s.is_finite() && s > 0.0 && s <= 1.0));

    // 3. Points separated by exactly 1 ULP: tests IEEE-754 strict partition guard.
    let ulp = FeatureMatrix::new(
        vec![1.0, 1.0_f64.next_up(), 1.0, 1.0_f64.next_up()],
        4,
        1,
        Vec::new(),
    )
    .expect("ulp");
    let forest_ulp = IsolationForest::fit(
        &ulp,
        IForestConfig {
            num_trees: 30,
            subsample_size: 4,
            ..IForestConfig::default()
        },
    )
    .expect("fit ulp");
    let rep_ulp = forest_ulp.score_matrix(&ulp).expect("score ulp");
    assert!(rep_ulp.scores.iter().all(|&s| s.is_finite()));

    // 4. Standardized AML features on a single-edge graph (many zero/constant columns -> must not yield NaN).
    let g = TransactionGraph::from_indexed_edges(
        3,
        &[IndexedTransaction {
            src: 0,
            dst: 1,
            amount: 500.0,
            timestamp: 1,
        }],
        GraphBuildOptions::default(),
    )
    .expect("g");
    let fm = AccountFeatureBuilder::build_feature_matrix(
        &g,
        &[],
        &FeaturePipelineConfig {
            standardize: true,
            ..FeaturePipelineConfig::default()
        },
    )
    .expect("fm");
    assert!(fm.as_slice().iter().all(|&v| v.is_finite()));
}

#[test]
fn robustness_singular_and_rank_deficient_lu_solve() {
    // Zero row
    assert!(matches!(
        lu_solve(&[1.0, 2.0, 0.0, 0.0], &[1.0, 1.0], 2),
        Err(AmlgraphError::InvalidParameter { .. })
    ));
    // Rank-1 3x3 matrix (row 2 = row 0 + row 1)
    assert!(matches!(
        lu_solve(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 7.0, 9.0],
            &[1.0, 2.0, 3.0],
            3
        ),
        Err(AmlgraphError::InvalidParameter { .. })
    ));
    // Empty n=0
    assert!(matches!(
        lu_solve(&[], &[], 0),
        Err(AmlgraphError::EmptyInput { .. })
    ));
}

#[test]
fn robustness_tiny_n_and_empty_graphs() {
    // V = 0 empty graph rejects across all graph algorithms cleanly.
    let empty_g = TransactionGraph::from_records(&[], GraphBuildOptions::default()).expect("empty");
    assert!(matches!(
        PageRankSolver::pagerank(&empty_g, &PageRankConfig::default()),
        Err(AmlgraphError::EmptyGraph { .. })
    ));
    assert!(matches!(
        PageRankSolver::personalized_pagerank(
            &empty_g,
            &[PprSeed {
                vertex: 0,
                weight: 1.0
            }],
            &PageRankConfig::default()
        ),
        Err(AmlgraphError::EmptyGraph { .. })
    ));
    assert!(matches!(
        StructuringDetector::detect(&empty_g, &StructuringConfig::default()),
        Err(AmlgraphError::EmptyGraph { .. })
    ));
    assert!(matches!(
        MotifDetector::detect_cycles(&empty_g, &CycleConfig::default()),
        Err(AmlgraphError::EmptyGraph { .. })
    ));
    assert!(matches!(
        MotifDetector::detect_layering_chains(&empty_g, &LayeringConfig::default()),
        Err(AmlgraphError::EmptyGraph { .. })
    ));
    assert!(matches!(
        AccountFeatureBuilder::build_feature_matrix(
            &empty_g,
            &[],
            &FeaturePipelineConfig::default()
        ),
        Err(AmlgraphError::EmptyGraph { .. })
    ));

    // V = 1 with a self-loop.
    let v1_g = TransactionGraph::from_indexed_edges(
        1,
        &[IndexedTransaction {
            src: 0,
            dst: 0,
            amount: 100.0,
            timestamp: 10,
        }],
        GraphBuildOptions::default(),
    )
    .expect("v1");
    let pr1 = PageRankSolver::pagerank(&v1_g, &PageRankConfig::default()).expect("pr1");
    assert!((pr1.scores[0] - 1.0).abs() < 1.0e-14);
    assert_eq!(
        MotifDetector::detect_cycles(&v1_g, &CycleConfig::default())
            .expect("cyc1")
            .total_cycles,
        0
    );

    // N = 1 Benford observation (mantissa variance = 0.0, OOM = 0.0).
    let b1 = BenfordAnalyzer::analyze_suite(&[999.0], &BenfordConfig::default()).expect("b1");
    assert_eq!(b1.used_count, 1);
    assert_eq!(b1.mantissa_arc.variance_mantissa, 0.0);
    assert_eq!(b1.mantissa_arc.order_of_magnitude, 0.0);

    // N = 1 FeatureMatrix rejected by IsolationForest::fit (needs >= 2).
    let fm1 = FeatureMatrix::new(vec![1.0, 2.0], 1, 2, Vec::new()).expect("fm1");
    assert!(matches!(
        IsolationForest::fit(&fm1, IForestConfig::default()),
        Err(AmlgraphError::InsufficientSampleSize { .. })
    ));
}

#[test]
fn robustness_extreme_parameters_and_boundary_constraints() {
    // Extreme weights (1e-150 to 1e150) & extreme i64 timestamps
    let g_ext = TransactionGraph::from_indexed_edges(
        3,
        &[
            IndexedTransaction {
                src: 0,
                dst: 1,
                amount: 1.0e-150,
                timestamp: i64::MIN / 2,
            },
            IndexedTransaction {
                src: 1,
                dst: 2,
                amount: 1.0e150,
                timestamp: 0,
            },
            IndexedTransaction {
                src: 2,
                dst: 0,
                amount: 1.0,
                timestamp: i64::MAX / 2,
            },
        ],
        GraphBuildOptions::default(),
    )
    .expect("ext");
    let pr_ext = PageRankSolver::pagerank(
        &g_ext,
        &PageRankConfig {
            damping: 0.99,
            max_iterations: 5000,
            tolerance: 1.0e-11,
            ..PageRankConfig::default()
        },
    )
    .expect("pr ext");
    assert!(pr_ext.converged);
    assert!((pr_ext.scores.iter().sum::<f64>() - 1.0).abs() < 1.0e-13);

    // Structuring exact band boundary: min_amount = 8_000.0 (inclusive), max_amount = 10_000.0 (exclusive),
    // window_seconds = 0 (simultaneous transactions only).
    let g_bnd = TransactionGraph::from_indexed_edges(
        4,
        &[
            IndexedTransaction {
                src: 1,
                dst: 0,
                amount: 8_000.0,
                timestamp: 500,
            }, // included
            IndexedTransaction {
                src: 2,
                dst: 0,
                amount: 9_999.99,
                timestamp: 500,
            }, // included
            IndexedTransaction {
                src: 3,
                dst: 0,
                amount: 10_000.0,
                timestamp: 500,
            }, // EXCLUDED (exact CTR)
        ],
        GraphBuildOptions::default(),
    )
    .expect("bnd");
    let s_rep = StructuringDetector::detect(
        &g_bnd,
        &StructuringConfig {
            window_seconds: 0,
            min_tx_count: 2,
            min_distinct_counterparties: 2,
            ..StructuringConfig::default()
        },
    )
    .expect("s_rep");
    assert_eq!(s_rep.total_band_edges_scanned, 2);
    assert_eq!(s_rep.fan_in_alerts.len(), 1);
    assert_eq!(s_rep.fan_in_alerts[0].tx_count, 2);
}

#[test]
fn robustness_invalid_configs_and_io_errors() {
    // PageRankConfig invalid values
    for bad_alpha in [0.0, -0.5, 1.0, 1.2, f64::NAN] {
        assert!(PageRankConfig {
            damping: bad_alpha,
            ..PageRankConfig::default()
        }
        .validate()
        .is_err());
    }
    assert!(PageRankConfig {
        tolerance: 0.0,
        ..PageRankConfig::default()
    }
    .validate()
    .is_err());
    assert!(PageRankConfig {
        max_iterations: 0,
        ..PageRankConfig::default()
    }
    .validate()
    .is_err());

    // IForestConfig invalid values
    assert!(IForestConfig {
        num_trees: 0,
        ..IForestConfig::default()
    }
    .validate()
    .is_err());
    assert!(IForestConfig {
        subsample_size: 1,
        ..IForestConfig::default()
    }
    .validate()
    .is_err());
    assert!(IForestConfig {
        max_depth: Some(0),
        ..IForestConfig::default()
    }
    .validate()
    .is_err());
    for bad_eta in [0.0, -0.1, 0.5, 0.9, f64::NAN] {
        assert!(IForestConfig {
            contamination: Some(bad_eta),
            ..IForestConfig::default()
        }
        .validate()
        .is_err());
    }
    for bad_thr in [0.0, 1.0, f64::NAN] {
        assert!(IForestConfig {
            score_threshold: bad_thr,
            ..IForestConfig::default()
        }
        .validate()
        .is_err());
    }

    // StructuringConfig / CycleConfig / LayeringConfig invalid values
    assert!(StructuringConfig {
        min_tx_count: 1,
        ..StructuringConfig::default()
    }
    .validate()
    .is_err());
    assert!(StructuringConfig {
        min_amount: 10_000.0,
        max_amount: 9_000.0,
        ..StructuringConfig::default()
    }
    .validate()
    .is_err());
    assert!(StructuringConfig {
        window_seconds: -1,
        ..StructuringConfig::default()
    }
    .validate()
    .is_err());
    assert!(CycleConfig {
        min_length: 1,
        ..CycleConfig::default()
    }
    .validate()
    .is_err());
    assert!(CycleConfig {
        min_length: 4,
        max_length: 3,
        ..CycleConfig::default()
    }
    .validate()
    .is_err());
    assert!(CycleConfig {
        max_cycles: Some(0),
        ..CycleConfig::default()
    }
    .validate()
    .is_err());
    assert!(LayeringConfig {
        min_hops: 1,
        ..LayeringConfig::default()
    }
    .validate()
    .is_err());
    assert!(LayeringConfig {
        max_chains: Some(0),
        ..LayeringConfig::default()
    }
    .validate()
    .is_err());

    // IO / CSV errors
    assert!(parse_csv_line("a,\"unterminated", 1).is_err());
    assert!(parse_timestamp_or_date("not-a-date", 1).is_err());
    assert!(inspect_csv_headers("/tmp/definitely_missing_amlgraph_file_12345.csv").is_err());
    assert!(read_transactions_from_reader(
        "src,dst\nA,B\n".as_bytes(),
        "src",
        "dst",
        "amount",
        None,
        false,
    )
    .is_err());
    assert!(read_numeric_column_from_reader("a\n1.0\n".as_bytes(), "missing_col", false).is_err());
    assert!(read_feature_matrix_from_reader("a,b\n1,2\n".as_bytes(), &["a", "c"], false).is_err());
}

#[test]
fn robustness_json_and_linalg_helpers() {
    let json = JsonValue::Object(vec![
        ("s".to_string(), JsonValue::Str("a\"b\nc".to_string())),
        ("i".to_string(), JsonValue::Int(-7)),
        ("u".to_string(), JsonValue::UInt(42)),
        ("f".to_string(), JsonValue::Float(1.25)),
        ("b".to_string(), JsonValue::Bool(false)),
        ("n".to_string(), JsonValue::Null),
        (
            "arr".to_string(),
            JsonValue::Array(vec![JsonValue::UInt(1)]),
        ),
    ]);
    let compact = json.to_compact_string().expect("compact");
    assert!(compact.contains("\"a\\\"b\\nc\""));
    assert!(JsonValue::Float(f64::NAN).to_compact_string().is_err());

    // Verify TransactionRecord builder, Kahan, csr_matvec errors.
    let rec = TransactionRecord {
        src_account: "S".to_string(),
        dst_account: "D".to_string(),
        amount: 250.0,
        timestamp: 100,
    };
    let g = TransactionGraph::from_records(&[rec], GraphBuildOptions::default()).expect("g");
    assert_eq!(g.account_id(0), Some("S"));
    assert_eq!(g.account_id(1), Some("D"));
    assert!(csr_matvec(&[], &[], &[], &[]).is_err());
    assert!(csr_matvec(&[0, 1], &[5], &[1.0], &[1.0]).is_err());
    assert!(dot_neumaier(&[1.0], &[1.0, 2.0]).is_err());
    assert!(l1_distance(&[1.0], &[1.0, 2.0]).is_err());
    assert!(linf_distance(&[1.0], &[1.0, 2.0]).is_err());

    let mut ks = KahanSum::new();
    ks.add(1.0);
    ks.add(2.0);
    assert_eq!(ks.total(), 3.0);
    assert!((l1_norm(&[-1.5, 2.5]) - 4.0).abs() < 1.0e-15);
    assert!((l2_norm(&[0.0, 0.0]) - 0.0).abs() < 1.0e-15);
    assert_eq!(harmonic_exact(0), 0.0);
    assert_eq!(harmonic_euler(0), 0.0);
}

#[test]
fn empirical_real_cms_and_fdic_and_parity_datasets() {
    if let Ok(real_dir) = env::var("REAL_DATA_DIR") {
        let cms_path = Path::new(&real_dir).join("cms_open_payments_real.csv");
        if cms_path.exists() {
            let (amounts, graph) =
                read_cms_open_payments_csv(&cms_path, GraphBuildOptions::default())
                    .expect("cms graph");
            assert_eq!(amounts.len(), 20_000);
            assert_eq!(graph.num_edges(), 20_000);
            let ben = BenfordAnalyzer::analyze_suite(&amounts, &BenfordConfig::default())
                .expect("cms benford");
            assert_eq!(ben.first_digit.degrees_of_freedom, 8);
            assert_eq!(ben.first_two_digits.degrees_of_freedom, 89);
            assert!(ben.first_digit.mad.is_finite());
        }

        let fdic_path = Path::new(&real_dir).join("fdic_call_reports_real.csv");
        if fdic_path.exists() {
            let assets =
                read_numeric_column(&fdic_path, "total_assets", false).expect("fdic assets");
            assert_eq!(assets.len(), 20_000);
            let ben_fdic = BenfordAnalyzer::analyze_suite(&assets, &BenfordConfig::default())
                .expect("fdic benford");
            assert_eq!(ben_fdic.used_count, 20_000);
            assert!(ben_fdic.first_digit.mad < 0.02);

            let fm = read_feature_matrix_csv(
                &fdic_path,
                &["total_assets", "total_deposits", "total_equity"],
                false,
            )
            .expect("fdic fm");
            assert!(fm.num_rows() > 15_000);
            let forest = IsolationForest::fit(&fm, IForestConfig::default()).expect("fdic fit");
            let rep = forest.score_matrix(&fm).expect("fdic score");
            assert_eq!(rep.scores.len(), fm.num_rows());
            assert!(rep
                .scores
                .iter()
                .all(|&s| s.is_finite() && s > 0.0 && s <= 1.0));
        }
    }

    // Validate parity.csv when present (V=2,000, E=10,000).
    let parity_csv = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("data")
        .join("parity.csv");
    if parity_csv.exists() {
        let g = read_transaction_graph_csv(
            &parity_csv,
            "src",
            "dst",
            "amount",
            Some("timestamp"),
            false,
            GraphBuildOptions::default(),
        )
        .expect("parity graph");
        assert_eq!(g.num_vertices(), 2_000);
        assert_eq!(g.num_edges(), 10_000);
        let pr = PageRankSolver::pagerank(&g, &PageRankConfig::default()).expect("parity pr");
        assert!(pr.converged);
        let cyc = MotifDetector::detect_cycles(&g, &CycleConfig::default()).expect("parity cyc");
        assert_eq!(cyc.total_cycles, 196);
        let str_rep =
            StructuringDetector::detect(&g, &StructuringConfig::default()).expect("parity str");
        assert_eq!(str_rep.fan_in_alerts.len(), 2);
        assert_eq!(str_rep.fan_out_alerts.len(), 2);

        // Verify unique vertex IDs in top-k output.
        let top10 = pr.top_k(10);
        let uniq: HashSet<usize> = top10.iter().map(|&(v, _)| v).collect();
        assert_eq!(uniq.len(), 10);
    }
}

// ============================================================================
// Category F: Stage 7 Adversarial Audit Regression Tests
// ============================================================================

#[test]
fn audit_temporal_cycle_equal_timestamp_row_permutation_invariance() {
    let perms: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let cfg = CycleConfig {
        mode: CycleMode::TemporalFlow,
        min_length: 2,
        max_length: 4,
        max_window_seconds: Some(3_600),
        min_amount: 10_000.0,
        min_retention_ratio: 0.85,
        max_retention_ratio: 1.05,
        max_cycles: None,
    };

    // Case 1: Equal-timestamp decaying 3-cycle where wrap-around ratio 20000/18050 = 1.108 > 1.05.
    // Only e0 = (0->1) is a valid flow-preserving starting edge; MUST find exactly 1 cycle
    // regardless of edge insertion order.
    let decaying = [
        IndexedTransaction {
            src: 0,
            dst: 1,
            amount: 20_000.0,
            timestamp: 1_000,
        },
        IndexedTransaction {
            src: 1,
            dst: 2,
            amount: 19_000.0,
            timestamp: 1_000,
        },
        IndexedTransaction {
            src: 2,
            dst: 0,
            amount: 18_050.0,
            timestamp: 1_000,
        },
    ];
    for p in perms {
        let ordered = [decaying[p[0]], decaying[p[1]], decaying[p[2]]];
        let g = TransactionGraph::from_indexed_edges(3, &ordered, GraphBuildOptions::default())
            .expect("decaying graph");
        let rep = MotifDetector::detect_cycles(&g, &cfg).expect("decaying cycles");
        assert_eq!(
            rep.total_cycles, 1,
            "decaying equal-ts cycle lost under perm {p:?}"
        );
        assert_eq!(rep.cycles[0].vertices, vec![0, 1, 2]);
    }

    // Case 2: Equal-timestamp constant 3-cycle where wrap-around ratio 1.0 is in [0.85, 1.05].
    // All 3 cyclic rotations are valid; canonical dedup MUST emit exactly 1 cycle under every perm.
    let constant = [
        IndexedTransaction {
            src: 0,
            dst: 1,
            amount: 20_000.0,
            timestamp: 1_000,
        },
        IndexedTransaction {
            src: 1,
            dst: 2,
            amount: 20_000.0,
            timestamp: 1_000,
        },
        IndexedTransaction {
            src: 2,
            dst: 0,
            amount: 20_000.0,
            timestamp: 1_000,
        },
    ];
    for p in perms {
        let ordered = [constant[p[0]], constant[p[1]], constant[p[2]]];
        let g = TransactionGraph::from_indexed_edges(3, &ordered, GraphBuildOptions::default())
            .expect("constant graph");
        let rep = MotifDetector::detect_cycles(&g, &cfg).expect("constant cycles");
        assert_eq!(
            rep.total_cycles, 1,
            "constant equal-ts cycle count wrong under perm {p:?}"
        );
    }
}

#[test]
fn audit_wave_parallel_capped_motifs_bit_identical_determinism() {
    let n = 1_500_usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(2026_7777);
    let mut edges = Vec::with_capacity(6_500);

    // Plant multiple 3-cycles and 3-hop layering chains across vertex blocks.
    for b in 0..12_usize {
        let base = b * 100;
        let ts = 1_700_000_000 + (b as i64) * 500;
        edges.push(IndexedTransaction {
            src: base,
            dst: base + 1,
            amount: 30_000.0,
            timestamp: ts,
        });
        edges.push(IndexedTransaction {
            src: base + 1,
            dst: base + 2,
            amount: 28_500.0,
            timestamp: ts + 60,
        });
        edges.push(IndexedTransaction {
            src: base + 2,
            dst: base,
            amount: 27_100.0,
            timestamp: ts + 120,
        });
        edges.push(IndexedTransaction {
            src: base + 10,
            dst: base + 11,
            amount: 50_000.0,
            timestamp: ts,
        });
        edges.push(IndexedTransaction {
            src: base + 11,
            dst: base + 12,
            amount: 47_500.0,
            timestamp: ts + 100,
        });
        edges.push(IndexedTransaction {
            src: base + 12,
            dst: base + 13,
            amount: 45_125.0,
            timestamp: ts + 200,
        });
    }
    for i in 0..6_000_usize {
        let src = rng.gen_range_usize(n).expect("src");
        let mut dst = rng.gen_range_usize(n).expect("dst");
        if dst == src {
            dst = (dst + 1) % n;
        }
        edges.push(IndexedTransaction {
            src,
            dst,
            amount: 100.0 + 4_000.0 * rng.next_f64(),
            timestamp: 1_700_000_000 + (i as i64) * 10,
        });
    }
    let g =
        TransactionGraph::from_indexed_edges(n, &edges, GraphBuildOptions::default()).expect("g");

    let full_topo = MotifDetector::detect_cycles_with_threads(
        &g,
        &CycleConfig {
            max_length: 3,
            max_cycles: None,
            ..CycleConfig::default()
        },
        1,
    )
    .expect("full topo");
    assert!(full_topo.total_cycles >= 12);

    for cap in [5, full_topo.total_cycles - 1, full_topo.total_cycles] {
        let cfg = CycleConfig {
            max_length: 3,
            max_cycles: Some(cap),
            ..CycleConfig::default()
        };
        let r1 = MotifDetector::detect_cycles_with_threads(&g, &cfg, 1).expect("1t");
        assert_eq!(r1.truncated, cap < full_topo.total_cycles);
        for t in [2, 4, 8] {
            let rt = MotifDetector::detect_cycles_with_threads(&g, &cfg, t).expect("mt");
            assert_eq!(r1, rt, "capped topo mismatch at cap={cap}, threads={t}");
        }
    }

    let full_lay =
        MotifDetector::detect_layering_chains_with_threads(&g, &LayeringConfig::default(), 1)
            .expect("full lay");
    assert!(full_lay.total_chains >= 12);

    for cap in [5, full_lay.total_chains - 1, full_lay.total_chains] {
        let cfg = LayeringConfig {
            max_chains: Some(cap),
            ..LayeringConfig::default()
        };
        let r1 = MotifDetector::detect_layering_chains_with_threads(&g, &cfg, 1).expect("1t");
        assert_eq!(r1.truncated, cap < full_lay.total_chains);
        for t in [2, 4, 8] {
            let rt = MotifDetector::detect_layering_chains_with_threads(&g, &cfg, t).expect("mt");
            assert_eq!(r1, rt, "capped layering mismatch at cap={cap}, threads={t}");
        }
    }
}

#[test]
fn audit_linalg_nan_inf_propagation_and_chi2_upper_tail() {
    // l2_norm must propagate NaN and +inf instead of returning 0.0 or NaN on +inf.
    assert!(l2_norm(&[0.0, f64::NAN]).is_nan());
    assert!(l2_norm(&[1.0, 2.0, 3.0, 4.0, f64::NAN]).is_nan());
    assert!(l2_norm(&[f64::INFINITY, f64::NAN]).is_nan());
    assert_eq!(l2_norm(&[1.0, f64::INFINITY]), f64::INFINITY);
    assert_eq!(l2_norm(&[f64::NEG_INFINITY, 0.0]), f64::INFINITY);

    // linf_distance and l1_distance must reject NaN and inf - inf cleanly.
    assert!(matches!(
        linf_distance(&[1.0, f64::NAN], &[1.0, 2.0]),
        Err(AmlgraphError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        linf_distance(&[f64::INFINITY], &[f64::INFINITY]),
        Err(AmlgraphError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        l1_distance(&[1.0, f64::NAN], &[1.0, 2.0]),
        Err(AmlgraphError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        l1_distance(&[f64::INFINITY], &[f64::INFINITY]),
        Err(AmlgraphError::NonFiniteValue { .. })
    ));

    // chi2_inv_cdf extreme upper-tail accuracy via regularized_gamma_q.
    // Compare against `exact_q = 1.0 - p` because `1.0_f64 - q_tail` rounds in binary64.
    for df in [1_usize, 8, 89] {
        for q_tail in [1.0e-10_f64, 1.0e-12, 1.0e-14] {
            let p = 1.0 - q_tail;
            let exact_q = 1.0 - p;
            let x = chi2_inv_cdf(p, df).expect("chi2_inv upper tail");
            let q_back = regularized_gamma_q(0.5 * (df as f64), 0.5 * x).expect("q_back");
            let rel_err = (q_back - exact_q).abs() / exact_q;
            assert!(
                rel_err < 1.0e-10,
                "df={df}, exact_q={exact_q:e}: x={x}, q_back={q_back:e}, rel_err={rel_err:e}"
            );
        }
    }
}

#[test]
fn audit_pagerank_prepared_graph_and_extreme_weight_scaling() {
    let base_edges = vec![
        IndexedTransaction {
            src: 0,
            dst: 1,
            amount: 3.0,
            timestamp: 1,
        },
        IndexedTransaction {
            src: 0,
            dst: 2,
            amount: 1.0,
            timestamp: 2,
        },
        IndexedTransaction {
            src: 1,
            dst: 2,
            amount: 2.0,
            timestamp: 3,
        },
        IndexedTransaction {
            src: 1,
            dst: 0,
            amount: 2.0,
            timestamp: 4,
        },
        IndexedTransaction {
            src: 2,
            dst: 0,
            amount: 5.0,
            timestamp: 5,
        },
    ];
    let g_base = TransactionGraph::from_indexed_edges(3, &base_edges, GraphBuildOptions::default())
        .expect("base");
    let cfg = PageRankConfig::default();
    let prep = PreparedPageRankGraph::prepare(&g_base, cfg.weight_mode, 1).expect("prep");
    let pr_prep = prep.pagerank(&cfg).expect("pr_prep");
    let pr_direct = PageRankSolver::pagerank(&g_base, &cfg).expect("pr_direct");
    assert_eq!(pr_prep, pr_direct);

    let seeds = [
        PprSeed {
            vertex: 0,
            weight: 3.0,
        },
        PprSeed {
            vertex: 2,
            weight: 1.0,
        },
    ];
    let ppr_prep = prep.personalized_pagerank(&seeds, &cfg).expect("ppr_prep");
    let ppr_direct =
        PageRankSolver::personalized_pagerank(&g_base, &seeds, &cfg).expect("ppr_direct");
    assert_eq!(ppr_prep, ppr_direct);

    // Extreme edge weights whose unscaled sum overflows f64::MAX (3e307 + 1e307) or approaches MIN_POSITIVE.
    for scale in [1.0e307_f64, 1.0e-305_f64] {
        let ext_edges: Vec<IndexedTransaction> = base_edges
            .iter()
            .map(|e| IndexedTransaction {
                amount: e.amount * scale,
                ..*e
            })
            .collect();
        let g_ext =
            TransactionGraph::from_indexed_edges(3, &ext_edges, GraphBuildOptions::default())
                .expect("ext");
        let pr_ext = PageRankSolver::pagerank(&g_ext, &cfg).expect("pr_ext");
        assert!(linf_distance(&pr_ext.scores, &pr_direct.scores).expect("linf") < 1.0e-12);

        let ext_seeds = [
            PprSeed {
                vertex: 0,
                weight: 3.0 * scale,
            },
            PprSeed {
                vertex: 2,
                weight: 1.0 * scale,
            },
        ];
        let ppr_ext =
            PageRankSolver::personalized_pagerank(&g_ext, &ext_seeds, &cfg).expect("ppr_ext");
        assert!(linf_distance(&ppr_ext.scores, &ppr_direct.scores).expect("linf") < 1.0e-12);
    }
}

#[test]
fn audit_rng_extreme_small_shape_beta_dirichlet_student_t() {
    let mut rng = Xoshiro256PlusPlus::from_seed(2026_8888);
    for _ in 0..200 {
        let b = rng.next_beta(1.0e-3, 1.0e-3).expect("beta small");
        assert!(b.is_finite() && (0.0..=1.0).contains(&b));

        let d = rng
            .next_dirichlet(&[1.0e-3, 1.0e-3, 1.0e-3])
            .expect("dir small");
        assert!(d.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
        assert!((d.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);

        let t = rng.next_student_t(0.05).expect("t small");
        assert!(!t.is_nan());
    }
}

#[test]
fn audit_io_calendar_validation_and_utf8_bom() {
    // Leap years accepted, invalid calendar days rejected.
    assert!(parse_timestamp_or_date("2024-02-29", 1).is_ok());
    assert!(parse_timestamp_or_date("2000-02-29", 1).is_ok());
    assert!(parse_timestamp_or_date("2025-02-29", 1).is_err());
    assert!(parse_timestamp_or_date("1900-02-29", 1).is_err());
    assert!(parse_timestamp_or_date("2025-02-30", 1).is_err());
    assert!(parse_timestamp_or_date("2025-04-31", 1).is_err());
    assert!(parse_timestamp_or_date("2025-01-00", 1).is_err());

    // UTF-8 BOM on line 1 must not corrupt header column matching.
    let bom_csv = "\u{FEFF}src,dst,amount,timestamp\nA,B,125.50,1700000000\n";
    let recs = read_transactions_from_reader(
        bom_csv.as_bytes(),
        "src",
        "dst",
        "amount",
        Some("timestamp"),
        true,
    )
    .expect("bom tx");
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].src_account, "A");

    let col = read_numeric_column_from_reader(
        "\u{FEFF}amount,label\n42.5,ok\n".as_bytes(),
        "amount",
        true,
    )
    .expect("bom col");
    assert_eq!(col, vec![42.5]);
}
