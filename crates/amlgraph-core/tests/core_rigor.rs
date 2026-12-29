//! Comprehensive mathematical rigor, exact parity, determinism, and empirical verification tests
//! for `amlgraph-core`.

use std::env;
use std::path::Path;

use amlgraph_core::benford::{BenfordAnalyzer, BenfordConfig, BenfordTestKind, ConformityLevel};
use amlgraph_core::error::AmlgraphError;
use amlgraph_core::features::{AccountFeatureBuilder, FeaturePipelineConfig, AML_FEATURE_NAMES};
use amlgraph_core::graph::{
    GraphBuildOptions, IndexedTransaction, TransactionGraph, TransactionGraphBuilder,
};
use amlgraph_core::iforest::{FeatureMatrix, HarmonicMode, IForestConfig, IsolationForest};
use amlgraph_core::io::{
    format_csv_field, parse_csv_line, parse_timestamp_or_date, read_feature_matrix_from_reader,
    read_numeric_column, read_numeric_column_from_reader, read_transactions_from_reader, JsonValue,
};
use amlgraph_core::linalg::{
    bst_average_path_length, chi2_cdf, chi2_inv_cdf, chi2_survival_pvalue, csr_matvec,
    dot_neumaier, erf, erfc, harmonic_euler, harmonic_exact, l1_distance, l1_norm, l2_norm,
    linf_distance, ln_gamma, log_sum_exp, lu_solve, normal_cdf, normal_inv_cdf,
    normal_two_sided_pvalue, regularized_gamma_p, regularized_gamma_q, KahanSum, NeumaierSum,
    WelfordStats,
};
use amlgraph_core::motifs::{CycleConfig, CycleMode, LayeringConfig, MotifDetector};
use amlgraph_core::pagerank::{
    DanglingPolicy, EdgeWeightMode, PageRankConfig, PageRankSolver, PprSeed,
};
use amlgraph_core::rng::{SplitMix64, Xoshiro256PlusPlus, Xoshiro256StarStar};
use amlgraph_core::structuring::{StructuringConfig, StructuringDetector, StructuringPatternKind};

#[test]
fn linalg_summation_and_welford_precision() {
    // Classic Neumaier test: 1.0 + 1e16 + 1.0 - 1e16 = 2.0 (naive loses the +1.0 terms).
    let mut neumaier = NeumaierSum::new();
    for &x in &[1.0, 1.0e16, 1.0, -1.0e16] {
        neumaier.add(x);
    }
    assert_eq!(neumaier.total(), 2.0);

    let mut kahan = KahanSum::new();
    for _ in 0..100_000 {
        kahan.add(0.1);
    }
    assert!((kahan.total() - 10_000.0).abs() < 1.0e-10);

    // Welford on huge shift (catastrophic cancellation in naive E[X^2] - E[X]^2).
    let mut ws = WelfordStats::new();
    let shift = 1.0e9;
    for &x in &[shift + 4.0, shift + 7.0, shift + 13.0, shift + 16.0] {
        assert!(ws.push(x).is_ok());
    }
    assert_eq!(ws.count(), 4);
    assert!((ws.mean().unwrap_or(0.0) - (shift + 10.0)).abs() < 1.0e-9);
    // Sample variance of {4, 7, 13, 16}: ((36 + 9 + 9 + 36) / 3) = 30.0.
    assert!((ws.variance_sample().unwrap_or(0.0) - 30.0).abs() < 1.0e-12);
    assert!((ws.variance_population().unwrap_or(0.0) - 22.5).abs() < 1.0e-12);

    // Log-sum-exp overflow protection.
    let lse = log_sum_exp(&[1000.0, 1000.0]).expect("finite log_sum_exp");
    assert!((lse - (1000.0 + std::f64::consts::LN_2)).abs() < 1.0e-12);

    assert!((l1_norm(&[-3.0, 4.0]) - 7.0).abs() < 1.0e-15);
    assert!((l2_norm(&[3.0e200, 4.0e200]) - 5.0e200).abs() < 1.0e186);
    assert!((l1_distance(&[1.0, 2.0], &[1.5, 0.5]).expect("l1") - 2.0).abs() < 1.0e-15);
    assert!((linf_distance(&[1.0, 2.0], &[1.5, 0.5]).expect("linf") - 1.5).abs() < 1.0e-15);
    assert!(
        (dot_neumaier(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).expect("dot") - 32.0).abs() < 1.0e-15
    );
}

#[test]
fn linalg_special_functions_exact_reference_values() {
    // Gamma(0.5) = sqrt(pi), Gamma(5) = 24, Gamma(0.25) = 3.6256099082219083.
    assert!((ln_gamma(0.5).expect("lg") - 0.5 * std::f64::consts::PI.ln()).abs() < 1.0e-14);
    assert!((ln_gamma(5.0).expect("lg") - 24.0_f64.ln()).abs() < 1.0e-14);
    assert!((ln_gamma(0.25).expect("lg") - 3.625_609_908_221_908_f64.ln()).abs() < 1.0e-13);

    // Exact closed-form chi2(df=2) survival: P(chi2_2 >= x) = exp(-x/2).
    for &x in &[
        0.0,
        0.5,
        2.0,
        5.991_464_547_107_979,
        13.815_510_557_964_274,
        40.0,
    ] {
        let p = chi2_survival_pvalue(x, 2).expect("chi2 df=2");
        let exact = (-0.5 * x).exp();
        assert!(
            (p - exact).abs() < 1.0e-13,
            "chi2(df=2, x={x}): got {p}, expected {exact}"
        );
    }

    // Known reference critical values for Benford DOFs: df=8, df=9, df=89 at alpha = 0.05.
    // Exact 95% quantiles: df=8 -> 15.50731305586545, df=9 -> 16.918977604620448, df=89 -> 112.02198574980785.
    let p_df8 = chi2_survival_pvalue(15.507_313_055_865_45, 8).expect("df8");
    assert!((p_df8 - 0.05).abs() < 1.0e-12, "df8 p={p_df8}");

    let p_df9 = chi2_survival_pvalue(16.918_977_604_620_448, 9).expect("df9");
    assert!((p_df9 - 0.05).abs() < 1.0e-12, "df9 p={p_df9}");

    let p_df89 = chi2_survival_pvalue(112.021_985_749_807_85, 89).expect("df89");
    assert!((p_df89 - 0.05).abs() < 1.0e-13, "df89 p={p_df89}");

    // Round-trip chi2_inv_cdf <-> chi2_cdf to 1e-11 across DOFs.
    for &(df, q) in &[(1, 0.95), (8, 0.95), (9, 0.99), (89, 0.95), (89, 0.01)] {
        let x = chi2_inv_cdf(q, df).expect("chi2_inv");
        let back = chi2_cdf(x, df).expect("chi2_cdf");
        assert!((back - q).abs() < 1.0e-11, "df={df} q={q}: back={back}");
    }

    // Normal CDF, inv CDF, erfc, erf, two-sided p-value.
    let p_196 = normal_two_sided_pvalue(1.959_963_984_540_054).expect("z=1.96");
    assert!((p_196 - 0.05).abs() < 1.0e-13, "p_196={p_196}");

    assert!((erf(1.0).expect("erf") + erfc(1.0).expect("erfc") - 1.0).abs() < 1.0e-14);
    for &p in &[1.0e-6, 0.001, 0.025, 0.5, 0.975, 0.999, 1.0 - 1.0e-6] {
        let z = normal_inv_cdf(p).expect("inv_cdf");
        let back = normal_cdf(z).expect("cdf");
        assert!((back - p).abs() < 1.0e-13, "p={p} z={z} back={back}");
    }

    // Complementarity P(a, x) + Q(a, x) = 1.
    for &(a, x) in &[(0.5, 0.1), (4.5, 4.0), (4.5, 6.0), (44.5, 50.0)] {
        let sum = regularized_gamma_p(a, x).expect("p") + regularized_gamma_q(a, x).expect("q");
        assert!((sum - 1.0).abs() < 1.0e-14);
    }

    // Harmonic numbers and BST path length c(n).
    assert_eq!(bst_average_path_length(1, false), 0.0);
    assert_eq!(bst_average_path_length(2, false), 1.0);
    assert!((harmonic_exact(4) - (1.0 + 0.5 + 1.0 / 3.0 + 0.25)).abs() < 1.0e-15);
    assert!(
        (harmonic_euler(255) - (255.0_f64.ln() + std::f64::consts::EULER_GAMMA)).abs() < 1.0e-15
    );
}

#[test]
fn linalg_lu_and_csr_matvec() {
    // Solve 3x3 system requiring row pivoting.
    let a = [
        0.0, 2.0, 1.0, //
        1.0, -2.0, -3.0, //
        -1.0, 1.0, 2.0,
    ];
    let b = [-8.0, 0.0, 3.0];
    let x = lu_solve(&a, &b, 3).expect("lu_solve");
    // Exact solution: x = [-4, -5, 2].
    assert!((x[0] - (-4.0)).abs() < 1.0e-13);
    assert!((x[1] - (-5.0)).abs() < 1.0e-13);
    assert!((x[2] - 2.0).abs() < 1.0e-13);

    let y = csr_matvec(
        &[0, 2, 5, 8],
        &[1, 2, 0, 1, 2, 0, 1, 2],
        &[2.0, 1.0, 1.0, -2.0, -3.0, -1.0, 1.0, 2.0],
        &x,
    )
    .expect("csr_matvec");
    for i in 0..3 {
        assert!((y[i] - b[i]).abs() < 1.0e-13);
    }
}

#[test]
fn rng_determinism_samplers_and_without_replacement() {
    let mut r1 = Xoshiro256PlusPlus::from_seed(42);
    let mut r2 = Xoshiro256PlusPlus::from_seed(42);
    for _ in 0..100 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }

    let mut sm = SplitMix64::new(7);
    assert_ne!(sm.next_u64(), sm.next_u64());

    let mut ss1 = Xoshiro256StarStar::from_seed(99);
    let mut ss2 = Xoshiro256StarStar::from_seed(99);
    for _ in 0..50 {
        assert_eq!(ss1.next_u64(), ss2.next_u64());
        let u = ss1.next_f64();
        let _ = ss2.next_f64();
        assert!((0.0..1.0).contains(&u));
    }

    // Floyd O(k) path (k <= n/4) and Fisher-Yates path (k > n/4).
    let s_small = r1
        .sample_without_replacement(100_000, 256)
        .expect("floyd sample");
    assert_eq!(s_small.len(), 256);
    let mut uniq = s_small.clone();
    uniq.sort_unstable();
    uniq.dedup();
    assert_eq!(uniq.len(), 256);
    assert!(uniq.iter().all(|&x| x < 100_000));

    let s_large = r1.sample_without_replacement(100, 60).expect("fy sample");
    assert_eq!(s_large.len(), 60);
    let mut uniq_l = s_large.clone();
    uniq_l.sort_unstable();
    uniq_l.dedup();
    assert_eq!(uniq_l.len(), 60);

    // Check moment sanity on Normal, Gamma, Beta, Dirichlet, Student-t.
    let mut norm_ws = WelfordStats::new();
    let mut gamma_ws = WelfordStats::new();
    for _ in 0..5_000 {
        let z = r1.next_normal(3.0, 2.0).expect("normal");
        norm_ws.push(z).expect("push");
        let g = r1.next_gamma(4.0, 1.5).expect("gamma"); // mean = 6.0, var = 9.0
        assert!(g > 0.0);
        gamma_ws.push(g).expect("push");
    }
    assert!((norm_ws.mean().unwrap_or(0.0) - 3.0).abs() < 0.15);
    assert!((norm_ws.variance_sample().unwrap_or(0.0) - 4.0).abs() < 0.35);
    assert!((gamma_ws.mean().unwrap_or(0.0) - 6.0).abs() < 0.2);

    let g_small = r1.next_gamma(0.4, 2.0).expect("gamma<1");
    assert!(g_small > 0.0 && g_small.is_finite());
    let b = r1.next_beta(2.0, 5.0).expect("beta");
    assert!((0.0..=1.0).contains(&b));
    let t = r1.next_student_t(5.0).expect("student_t");
    assert!(t.is_finite());
    let dir = r1.next_dirichlet(&[1.0, 2.0, 3.0]).expect("dirichlet");
    assert_eq!(dir.len(), 3);
    assert!((dir.iter().sum::<f64>() - 1.0).abs() < 1.0e-14);
}

#[test]
fn graph_csr_csc_canonical_ordering_and_summary() {
    let mut b = TransactionGraphBuilder::new();
    // Insert deliberately out of timestamp order to verify canonical sorting.
    b.add_transaction("A", "B", 500.0, 300).expect("e0");
    b.add_transaction("A", "C", 250.0, 100).expect("e1");
    b.add_transaction("A", "B", 750.0, 100).expect("e2");
    b.add_transaction("B", "B", 100.0, 200).expect("e3"); // self-loop

    let g = b.build().expect("build");
    assert_eq!(g.num_vertices(), 3);
    assert_eq!(g.num_edges(), 4);
    assert_eq!(g.dangling_nodes(), &[2]); // C is dangling

    let a = g.vertex_id("A").expect("A");
    let b_idx = g.vertex_id("B").expect("B");
    let c = g.vertex_id("C").expect("C");

    // Outgoing from A sorted by (timestamp, dst, edge_id):
    // e2: (ts=100, dst=B=1), e1: (ts=100, dst=C=2), e0: (ts=300, dst=B=1)
    assert_eq!(g.out_edge_ids(a).expect("out"), &[2, 1, 0]);
    assert_eq!(g.out_targets(a).expect("targets"), &[b_idx, c, b_idx]);
    assert!((g.out_weight(a).expect("w") - 1500.0).abs() < 1.0e-12);
    assert!((g.in_weight(b_idx).expect("w") - 1350.0).abs() < 1.0e-12);

    let sum = g.summary().expect("summary");
    assert_eq!(sum.num_vertices, 3);
    assert_eq!(sum.num_edges, 4);
    assert_eq!(sum.num_dangling, 1);
    assert_eq!(sum.num_self_loops, 1);
    assert!((sum.total_volume - 1600.0).abs() < 1.0e-12);
    assert_eq!(sum.min_timestamp, Some(100));
    assert_eq!(sum.max_timestamp, Some(300));

    // Verify self-loop filtering via from_indexed_edges.
    let g_no_self = TransactionGraph::from_indexed_edges(
        3,
        &[
            IndexedTransaction {
                src: 0,
                dst: 1,
                amount: 100.0,
                timestamp: 10,
            },
            IndexedTransaction {
                src: 1,
                dst: 1,
                amount: 50.0,
                timestamp: 20,
            },
        ],
        GraphBuildOptions {
            allow_self_loops: false,
            validate_positive_amounts: true,
        },
    )
    .expect("no_self");
    assert_eq!(g_no_self.num_edges(), 1);
    assert_eq!(g_no_self.summary().expect("sum").num_self_loops, 0);
}

#[test]
fn structuring_exact_fan_in_fan_out_and_intensity() {
    let mut builder = TransactionGraphBuilder::new();
    // Plant a Fan-In smurfing ring into account "HUB_IN" (3 mules, near $9,500 each within 12h).
    builder
        .add_transaction("MULE_1", "HUB_IN", 9_500.0, 1_000)
        .expect("t");
    builder
        .add_transaction("MULE_2", "HUB_IN", 9_800.0, 20_000)
        .expect("t");
    builder
        .add_transaction("MULE_3", "HUB_IN", 9_900.0, 40_000)
        .expect("t");
    // Add an out-of-band $15,000 transfer (above CTR) and a $500 transfer (below band).
    builder
        .add_transaction("LEGIT_1", "HUB_IN", 15_000.0, 25_000)
        .expect("t");
    builder
        .add_transaction("LEGIT_2", "HUB_IN", 500.0, 26_000)
        .expect("t");

    // Plant a Fan-Out smurfing ring from "HUB_OUT" to 3 recipients (4 tx total, 3 distinct CPs).
    builder
        .add_transaction("HUB_OUT", "REC_1", 9_000.0, 100_000)
        .expect("t");
    builder
        .add_transaction("HUB_OUT", "REC_2", 9_000.0, 110_000)
        .expect("t");
    builder
        .add_transaction("HUB_OUT", "REC_3", 9_000.0, 120_000)
        .expect("t");
    builder
        .add_transaction("HUB_OUT", "REC_1", 9_000.0, 130_000)
        .expect("t");

    // Non-qualifying cluster: only 1 distinct counterparty (fails min_distinct_counterparties = 2).
    builder
        .add_transaction("SINGLE_SRC", "SINGLE_DST", 9_200.0, 500_000)
        .expect("t");
    builder
        .add_transaction("SINGLE_SRC", "SINGLE_DST", 9_300.0, 501_000)
        .expect("t");
    builder
        .add_transaction("SINGLE_SRC", "SINGLE_DST", 9_400.0, 502_000)
        .expect("t");

    let graph = builder.build().expect("build");
    let cfg = StructuringConfig::default();
    let report = StructuringDetector::detect(&graph, &cfg).expect("detect");

    assert_eq!(report.total_band_edges_scanned, 10);
    assert_eq!(report.fan_in_alerts.len(), 1);
    assert_eq!(report.fan_out_alerts.len(), 1);

    let fi = &report.fan_in_alerts[0];
    assert_eq!(fi.vertex, graph.vertex_id("HUB_IN").expect("hub_in"));
    assert_eq!(fi.kind, StructuringPatternKind::FanIn);
    assert_eq!(fi.tx_count, 3);
    assert_eq!(fi.distinct_counterparties, 3);
    assert_eq!(fi.total_qualifying_edges, 3);
    assert!((fi.total_amount - 29_200.0).abs() < 1.0e-12);
    // Exact intensity formula check:
    // pi = [(1500/2000), (1800/2000), (1900/2000)] = [0.75, 0.90, 0.95], mean_pi = 2.60/3
    // sigma = (29200/10000) * (0.5 + 0.5 * 2.60/3) * (3/3)
    let expected_fi_sigma = 2.92 * (0.5 + 0.5 * (2.60 / 3.0)) * 1.0;
    assert!((fi.intensity_score - expected_fi_sigma).abs() < 1.0e-12);

    let fo = &report.fan_out_alerts[0];
    assert_eq!(fo.vertex, graph.vertex_id("HUB_OUT").expect("hub_out"));
    assert_eq!(fo.kind, StructuringPatternKind::FanOut);
    assert_eq!(fo.tx_count, 4);
    assert_eq!(fo.distinct_counterparties, 3);
    assert_eq!(fo.total_qualifying_edges, 4);
    assert!((fo.total_amount - 36_000.0).abs() < 1.0e-12);
    // pi = 0.5 for all 4 edges -> sigma = 3.6 * 0.75 * (3/4) = 2.025
    assert!((fo.intensity_score - 2.025).abs() < 1.0e-12);
}

#[test]
fn motifs_exact_cycles_topological_temporal_and_layering() {
    // Complete directed graph K_4 without self-loops:
    // Exact elementary cycles:
    // Length 2: C(4, 2) = 6
    // Length 3: C(4, 3) * 2! = 8
    // Length 4: C(4, 4) * 3! = 6
    // Total = 20 elementary directed cycles!
    let mut edges = Vec::new();
    let mut ts = 100_i64;
    for u in 0..4 {
        for v in 0..4 {
            if u != v {
                edges.push(IndexedTransaction {
                    src: u,
                    dst: v,
                    amount: 10_000.0,
                    timestamp: ts,
                });
                // Add parallel edge to verify simple-cycle deduplication.
                edges.push(IndexedTransaction {
                    src: u,
                    dst: v,
                    amount: 5_000.0,
                    timestamp: ts + 1,
                });
                ts += 10;
            }
        }
    }
    let k4 =
        TransactionGraph::from_indexed_edges(4, &edges, GraphBuildOptions::default()).expect("k4");
    let topo = MotifDetector::detect_cycles(
        &k4,
        &CycleConfig {
            mode: CycleMode::TopologicalSimple,
            min_length: 2,
            max_length: 4,
            ..CycleConfig::default()
        },
    )
    .expect("topo cycles");
    assert!(!topo.truncated);
    assert_eq!(topo.total_cycles, 20);
    assert_eq!(topo.count_by_length, vec![(2, 6), (3, 8), (4, 6)]);

    // Test truncation behavior: cap = 20 is exact (not truncated), cap = 19 is truncated.
    let cap_exact = MotifDetector::detect_cycles(
        &k4,
        &CycleConfig {
            max_cycles: Some(20),
            ..CycleConfig::default()
        },
    )
    .expect("cap 20");
    assert_eq!(cap_exact.total_cycles, 20);
    assert!(!cap_exact.truncated);

    let cap_trunc = MotifDetector::detect_cycles(
        &k4,
        &CycleConfig {
            max_cycles: Some(19),
            ..CycleConfig::default()
        },
    )
    .expect("cap 19");
    assert_eq!(cap_trunc.total_cycles, 19);
    assert!(cap_trunc.truncated);

    // Temporal cycle with equal timestamps (must count exactly ONCE, not L times)
    // plus a causal 3-hop layering chain 0 -> 1 -> 2 -> 3 with 5% fee per hop.
    let temporal_graph = TransactionGraph::from_indexed_edges(
        6,
        &[
            // Equal-timestamp 3-cycle: 0 -> 1 -> 2 -> 0 at t = 1000
            IndexedTransaction {
                src: 0,
                dst: 1,
                amount: 20_000.0,
                timestamp: 1000,
            },
            IndexedTransaction {
                src: 1,
                dst: 2,
                amount: 19_000.0,
                timestamp: 1000,
            },
            IndexedTransaction {
                src: 2,
                dst: 0,
                amount: 18_050.0,
                timestamp: 1000,
            },
            // Causal 3-hop layering chain: 3 -> 4 -> 5 -> 0 (note 0 has outgoing at t=1000, earlier than 2000)
            IndexedTransaction {
                src: 3,
                dst: 4,
                amount: 50_000.0,
                timestamp: 2000,
            },
            IndexedTransaction {
                src: 4,
                dst: 5,
                amount: 47_500.0,
                timestamp: 2500,
            },
            IndexedTransaction {
                src: 5,
                dst: 0,
                amount: 45_125.0,
                timestamp: 3000,
            },
        ],
        GraphBuildOptions::default(),
    )
    .expect("temporal graph");

    let temp_cycles = MotifDetector::detect_cycles(
        &temporal_graph,
        &CycleConfig {
            mode: CycleMode::TemporalFlow,
            min_length: 2,
            max_length: 4,
            max_window_seconds: Some(3600),
            min_amount: 10_000.0,
            min_retention_ratio: 0.85,
            max_retention_ratio: 1.05,
            max_cycles: None,
        },
    )
    .expect("temporal cycles");
    assert_eq!(temp_cycles.total_cycles, 1);
    assert_eq!(temp_cycles.cycles[0].vertices, vec![0, 1, 2]);
    assert_eq!(temp_cycles.cycles[0].duration_seconds, 0);

    let layering = MotifDetector::detect_layering_chains(
        &temporal_graph,
        &LayeringConfig {
            min_hops: 3,
            max_hops: 5,
            min_initial_amount: 40_000.0,
            ..LayeringConfig::default()
        },
    )
    .expect("layering");
    assert_eq!(layering.total_chains, 1);
    assert_eq!(layering.chains[0].vertices, vec![3, 4, 5, 0]);
    assert!((layering.chains[0].cumulative_retention - (45_125.0 / 50_000.0)).abs() < 1.0e-14);
    assert_eq!(layering.origin_counts[3], 1);
    assert_eq!(layering.intermediary_counts[4], 1);
    assert_eq!(layering.intermediary_counts[5], 1);
    assert_eq!(layering.terminal_counts[0], 1);
}

#[test]
fn pagerank_and_ppr_exact_linear_system_parity_and_thread_invariance() {
    // Directed weighted multigraph with a dangling node (vertex 4), parallel edges, and a cycle.
    let edges = [
        IndexedTransaction {
            src: 0,
            dst: 1,
            amount: 100.0,
            timestamp: 1,
        },
        IndexedTransaction {
            src: 0,
            dst: 1,
            amount: 50.0,
            timestamp: 2,
        }, // parallel edge -> total 150
        IndexedTransaction {
            src: 0,
            dst: 2,
            amount: 50.0,
            timestamp: 3,
        },
        IndexedTransaction {
            src: 1,
            dst: 2,
            amount: 80.0,
            timestamp: 4,
        },
        IndexedTransaction {
            src: 1,
            dst: 3,
            amount: 20.0,
            timestamp: 5,
        },
        IndexedTransaction {
            src: 2,
            dst: 0,
            amount: 60.0,
            timestamp: 6,
        },
        IndexedTransaction {
            src: 2,
            dst: 4,
            amount: 40.0,
            timestamp: 7,
        },
        IndexedTransaction {
            src: 3,
            dst: 4,
            amount: 100.0,
            timestamp: 8,
        },
    ];
    let graph = TransactionGraph::from_indexed_edges(5, &edges, GraphBuildOptions::default())
        .expect("graph");
    let alpha = 0.85_f64;

    // Exact transition matrix P (rows 0..4; row 4 is dangling):
    // Row 0: [0, 0.75, 0.25, 0, 0]
    // Row 1: [0, 0, 0.8, 0.2, 0]
    // Row 2: [0.6, 0, 0, 0, 0.4]
    // Row 3: [0, 0, 0, 0, 1.0]
    // Row 4: dangling -> d
    let solve_exact = |v: [f64; 5], d: [f64; 5]| -> Vec<f64> {
        let p = [
            [0.0, 0.75, 0.25, 0.0, 0.0],
            [0.0, 0.0, 0.80, 0.20, 0.0],
            [0.60, 0.0, 0.0, 0.0, 0.40],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            d,
        ];
        // Solve (I - alpha * P^T) r = (1 - alpha) v.
        let mut a = vec![0.0_f64; 25];
        let mut rhs = vec![0.0_f64; 5];
        for i in 0..5 {
            rhs[i] = (1.0 - alpha) * v[i];
            for j in 0..5 {
                let delta = if i == j { 1.0 } else { 0.0 };
                a[i * 5 + j] = delta - alpha * p[j][i];
            }
        }
        lu_solve(&a, &rhs, 5).expect("exact lu")
    };

    // 1. Global PageRank exact parity check (< 1e-11, far tighter than 1e-10 target).
    let pr = PageRankSolver::pagerank(&graph, &PageRankConfig::default()).expect("pr");
    assert!(pr.converged);
    assert!((pr.scores.iter().sum::<f64>() - 1.0).abs() < 1.0e-14);
    let exact_pr = solve_exact([0.2; 5], [0.2; 5]);
    assert!(l1_distance(&pr.scores, &exact_pr).expect("l1") < 1.0e-11);
    assert!(linf_distance(&pr.scores, &exact_pr).expect("linf") < 1.0e-11);

    // 2. Personalized PageRank (Personalization dangling policy) exact parity check.
    let seeds = [
        PprSeed {
            vertex: 0,
            weight: 3.0,
        },
        PprSeed {
            vertex: 3,
            weight: 1.0,
        },
    ];
    let ppr = PageRankSolver::personalized_pagerank(&graph, &seeds, &PageRankConfig::default())
        .expect("ppr");
    assert!(ppr.converged);
    let v_ppr = [0.75, 0.0, 0.0, 0.25, 0.0];
    let exact_ppr = solve_exact(v_ppr, v_ppr);
    assert!(l1_distance(&ppr.scores, &exact_ppr).expect("l1") < 1.0e-11);
    assert!(linf_distance(&ppr.scores, &exact_ppr).expect("linf") < 1.0e-11);

    // 3. Personalized PageRank (Uniform dangling policy) exact parity check.
    let ppr_unif = PageRankSolver::personalized_pagerank(
        &graph,
        &seeds,
        &PageRankConfig {
            dangling_policy: DanglingPolicy::Uniform,
            ..PageRankConfig::default()
        },
    )
    .expect("ppr_unif");
    let exact_ppr_unif = solve_exact(v_ppr, [0.2; 5]);
    assert!(l1_distance(&ppr_unif.scores, &exact_ppr_unif).expect("l1") < 1.0e-11);

    // 4. All-dangling graph (E = 0) converges in 1 iteration.
    let empty_edges =
        TransactionGraph::from_indexed_edges(4, &[], GraphBuildOptions::default()).expect("e0");
    let pr_e0 = PageRankSolver::pagerank(&empty_edges, &PageRankConfig::default()).expect("pr_e0");
    assert!(pr_e0.converged);
    assert_eq!(pr_e0.iterations, 1);
    assert_eq!(pr_e0.scores, vec![0.25; 4]);

    // 5. Bit-identical multi-threaded invariance on a larger synthetic graph (V=3000, E=15000).
    let mut rng = Xoshiro256PlusPlus::from_seed(12345);
    let mut big_edges = Vec::with_capacity(15_000);
    for t in 0..15_000_i64 {
        let src = rng.gen_range_usize(3_000).expect("src");
        let dst = rng.gen_range_usize(3_000).expect("dst");
        let amount = 100.0 + 9_900.0 * rng.next_f64();
        big_edges.push(IndexedTransaction {
            src,
            dst,
            amount,
            timestamp: t,
        });
    }
    let big_g =
        TransactionGraph::from_indexed_edges(3_000, &big_edges, GraphBuildOptions::default())
            .expect("big");
    let r_1t = PageRankSolver::pagerank(
        &big_g,
        &PageRankConfig {
            num_threads: 1,
            weight_mode: EdgeWeightMode::AmountWeighted,
            ..PageRankConfig::default()
        },
    )
    .expect("1t");
    let r_4t = PageRankSolver::pagerank(
        &big_g,
        &PageRankConfig {
            num_threads: 4,
            weight_mode: EdgeWeightMode::AmountWeighted,
            ..PageRankConfig::default()
        },
    )
    .expect("4t");
    assert_eq!(r_1t.scores, r_4t.scores);
    assert_eq!(r_1t.iterations, r_4t.iterations);
}

#[test]
fn benford_boundary_digits_exact_conformity_and_structuring_detection() {
    // 1. Exact IEEE-754 boundary digit checks (immune to 10^-3 / 10^3 binary rounding).
    let boundary_cases = [
        (0.001_f64, 1_u8, 0_u8, 10_u8),
        (0.01_f64, 1, 0, 10),
        (0.1_f64, 1, 0, 10),
        (1.0_f64, 1, 0, 10),
        (10.0_f64, 1, 0, 10),
        (1000.0_f64, 1, 0, 10),
        (5.0_f64, 5, 0, 50),
        (9.99_f64, 9, 9, 99),
        (9999.99_f64, 9, 9, 99),
        (29.0_f64, 2, 9, 29),
        (1.0e-300_f64, 1, 0, 10),
        (f64::MIN_POSITIVE, 2, 2, 22),
        (f64::MAX, 1, 7, 17),
    ];
    for (val, exp_d1, exp_d2, exp_d12) in boundary_cases {
        let rep = BenfordAnalyzer::analyze_suite(&[val], &BenfordConfig::default())
            .expect("single benford");
        assert_eq!(
            rep.first_digit.digits[usize::from(exp_d1 - 1)].observed_count,
            1,
            "val={val}"
        );
        assert_eq!(
            rep.second_digit.digits[usize::from(exp_d2)].observed_count,
            1,
            "val={val}"
        );
        assert_eq!(
            rep.first_two_digits.digits[usize::from(exp_d12 - 10)].observed_count,
            1,
            "val={val}"
        );
    }

    // 2. Exact synthetic Benford sample: 10^(U[0, 5)) must achieve Close conformity.
    let mut rng = Xoshiro256PlusPlus::from_seed(2026);
    let benford_sample: Vec<f64> = (0..25_000)
        .map(|_| 10.0_f64.powf(5.0 * rng.next_f64()))
        .collect();
    let clean = BenfordAnalyzer::analyze_suite(&benford_sample, &BenfordConfig::default())
        .expect("clean benford");
    assert_eq!(clean.first_digit.degrees_of_freedom, 8);
    assert_eq!(clean.second_digit.degrees_of_freedom, 9);
    assert_eq!(clean.first_two_digits.degrees_of_freedom, 89);
    assert_eq!(clean.first_digit.conformity, ConformityLevel::Close);
    assert_eq!(clean.second_digit.conformity, ConformityLevel::Close);
    assert_eq!(clean.first_two_digits.conformity, ConformityLevel::Close);
    assert!((clean.mantissa_arc.mean_mantissa - 0.5).abs() < 0.01);
    assert!((clean.mantissa_arc.variance_mantissa - (1.0 / 12.0)).abs() < 0.005);
    assert!(clean.mantissa_arc.order_of_magnitude > 4.9);

    // 3. Smurfing-contaminated sample ($9,800-$9,999 spike) must trigger Nonconformity and huge Z at D12=98,99.
    let mut smurfed = benford_sample;
    for _ in 0..3_000 {
        smurfed.push(9_800.0 + 199.0 * rng.next_f64());
    }
    let fraud = BenfordAnalyzer::analyze_suite(&smurfed, &BenfordConfig::default())
        .expect("smurfed benford");
    assert_eq!(fraud.first_digit.conformity, ConformityLevel::Nonconformity);
    assert_eq!(
        fraud.first_two_digits.conformity,
        ConformityLevel::Nonconformity
    );
    let d98 = fraud.first_two_digits.digits[98 - 10];
    let d99 = fraud.first_two_digits.digits[99 - 10];
    assert!(d98.z_statistic > 20.0 && d98.deviation > 0.0);
    assert!(d99.z_statistic > 20.0 && d99.deviation > 0.0);

    // 4. Filtering audit counts (NaN, Inf, negative, zero, below min_value).
    let mixed = [f64::NAN, f64::INFINITY, -50.0, 0.0, 5.0, 12.34, 98.76];
    let filt = BenfordAnalyzer::analyze_suite(
        &mixed,
        &BenfordConfig {
            use_absolute_value: false,
            min_value: Some(10.0),
        },
    )
    .expect("filtered");
    assert_eq!(filt.total_input, 7);
    assert_eq!(filt.excluded_non_finite, 2);
    assert_eq!(filt.excluded_non_positive, 2);
    assert_eq!(filt.excluded_below_min, 1);
    assert_eq!(filt.used_count, 2);

    // Direct standalone analyze_test and mantissa_arc_test parity with analyze_suite.
    let d1_only = BenfordAnalyzer::analyze_test(
        &mixed,
        BenfordTestKind::FirstDigit,
        &BenfordConfig {
            use_absolute_value: false,
            min_value: Some(10.0),
        },
    )
    .expect("d1_only");
    assert_eq!(d1_only, filt.first_digit);

    let arc_only = BenfordAnalyzer::mantissa_arc_test(
        &mixed,
        &BenfordConfig {
            use_absolute_value: false,
            min_value: Some(10.0),
        },
    )
    .expect("arc_only");
    assert_eq!(arc_only, filt.mantissa_arc);
}

#[test]
fn iforest_outlier_separation_and_thread_invariance() {
    let mut rng = Xoshiro256PlusPlus::from_seed(777);
    let n_normal = 500_usize;
    let n_anom = 10_usize;
    let n = n_normal + n_anom;
    let p = 4_usize;
    let mut data = Vec::with_capacity(n * p);

    for _ in 0..n_normal {
        for _ in 0..p {
            data.push(rng.next_standard_normal());
        }
    }
    for _ in 0..n_anom {
        for _ in 0..p {
            data.push(10.0 + 0.5 * rng.next_standard_normal());
        }
    }
    let matrix = FeatureMatrix::new(data, n, p, Vec::new()).expect("matrix");

    let cfg_1t = IForestConfig {
        num_trees: 200,
        subsample_size: 256,
        seed: 0xDEAD_BEEF,
        num_threads: 1,
        contamination: Some(0.02),
        ..IForestConfig::default()
    };
    let cfg_4t = IForestConfig {
        num_threads: 4,
        ..cfg_1t
    };

    let f1 = IsolationForest::fit(&matrix, cfg_1t).expect("fit 1t");
    let f4 = IsolationForest::fit(&matrix, cfg_4t).expect("fit 4t");
    assert_eq!(f1.trees(), f4.trees());

    let r1 = f1.score_matrix(&matrix).expect("score 1t");
    let r4 = f4.score_matrix(&matrix).expect("score 4t");
    assert_eq!(r1.scores, r4.scores);
    assert_eq!(r1.mean_path_lengths, r4.mean_path_lengths);

    // Every single planted outlier (indices 500..510) must rank inside top 12 and have score > 0.65.
    let top_12: Vec<usize> = r1.top_k(12).into_iter().map(|(i, _)| i).collect();
    let hits = (n_normal..n).filter(|idx| top_12.contains(idx)).count();
    assert_eq!(hits, n_anom, "expected all 10 planted anomalies in top 12");
    for (i, &score) in r1.scores.iter().enumerate().take(n).skip(n_normal) {
        assert!(score > 0.65, "outlier score too low: {score}");
        let single = f1
            .score_row(matrix.row(i).expect("row"))
            .expect("score_row");
        assert!((single - score).abs() < 1.0e-15);
    }

    // ExactHarmonic mode sanity check.
    let f_exact = IsolationForest::fit(
        &matrix,
        IForestConfig {
            harmonic_mode: HarmonicMode::ExactHarmonic,
            num_trees: 50,
            ..cfg_1t
        },
    )
    .expect("fit exact");
    let r_exact = f_exact.score_matrix(&matrix).expect("score exact");
    assert!(r_exact.scores.iter().all(|&s| s > 0.0 && s <= 1.0));
}

#[test]
fn end_to_end_aml_feature_pipeline_and_io() {
    let csv_data = "\
src,dst,amount,date
A0,A1,9500.0,01/15/2025
A2,A1,9600.0,01/15/2025
A3,A1,9700.0,01/15/2025
A1,A4,25000.0,01/16/2025
A4,A5,24000.0,01/16/2025
A5,A0,23000.0,01/16/2025
A6,A7,120.50,2025-01-17
";
    let records = read_transactions_from_reader(
        csv_data.as_bytes(),
        "src",
        "dst",
        "amount",
        Some("date"),
        true,
    )
    .expect("read tx");
    assert_eq!(records.len(), 7);
    assert_eq!(
        parse_timestamp_or_date("2025-01-15", 1).expect("ymd"),
        parse_timestamp_or_date("01/15/2025", 1).expect("mdy")
    );

    let graph =
        TransactionGraph::from_records(&records, GraphBuildOptions::default()).expect("graph");
    let a1 = graph.vertex_id("A1").expect("A1");

    let feat_mat = AccountFeatureBuilder::build_feature_matrix(
        &graph,
        &[PprSeed {
            vertex: a1,
            weight: 1.0,
        }],
        &FeaturePipelineConfig {
            standardize: true,
            ..FeaturePipelineConfig::default()
        },
    )
    .expect("features");
    assert_eq!(feat_mat.num_rows(), graph.num_vertices());
    assert_eq!(feat_mat.num_cols(), AML_FEATURE_NAMES.len());

    let forest = IsolationForest::fit(
        &feat_mat,
        IForestConfig {
            num_trees: 50,
            subsample_size: 8,
            ..IForestConfig::default()
        },
    )
    .expect("fit");
    let report = forest.score_matrix(&feat_mat).expect("score");
    assert_eq!(report.scores.len(), graph.num_vertices());

    // CSV/JSON round-trip helpers.
    assert_eq!(
        parse_csv_line("a,\"b,c\",\"d\"\"e\"", 1).expect("csv"),
        vec!["a", "b,c", "d\"e"]
    );
    assert_eq!(format_csv_field("a,b"), "\"a,b\"");
    let nums = read_numeric_column_from_reader("x,y\n1,2.5\n3,\n4,5.5\n".as_bytes(), "y", false)
        .expect("nums");
    assert_eq!(nums, vec![2.5, 5.5]);
    let fm = read_feature_matrix_from_reader(
        "f1,f2\n1.0,2.0\n3.0,\n5.0,6.0\n".as_bytes(),
        &["f1", "f2"],
        false,
    )
    .expect("fm");
    assert_eq!(fm.num_rows(), 2);
    assert_eq!(fm.num_cols(), 2);

    let js = JsonValue::Object(vec![("ok".to_string(), JsonValue::Bool(true))])
        .to_compact_string()
        .expect("json");
    assert_eq!(js, "{\"ok\":true}");

    // Empty graph must return structured EmptyGraph error (never panic).
    let empty = TransactionGraph::from_records(&[], GraphBuildOptions::default()).expect("empty");
    assert!(matches!(
        PageRankSolver::pagerank(&empty, &PageRankConfig::default()),
        Err(AmlgraphError::EmptyGraph { .. })
    ));
}

#[test]
fn real_empirical_cms_open_payments_benford_smoke() {
    let Ok(real_dir) = env::var("REAL_DATA_DIR") else {
        return;
    };
    let cms_path = Path::new(&real_dir).join("cms_open_payments_real.csv");
    if !cms_path.exists() {
        return;
    }
    let amounts = read_numeric_column(&cms_path, "amount_usd", false).expect("read cms");
    assert_eq!(amounts.len(), 20_000);
    let report =
        BenfordAnalyzer::analyze_suite(&amounts, &BenfordConfig::default()).expect("cms benford");
    assert_eq!(report.used_count, 20_000);
    assert!(report.first_digit.chi2_stat.is_finite() && report.first_digit.chi2_stat >= 0.0);
    assert!(report.first_digit.mad.is_finite() && report.first_digit.mad < 0.05);
    assert!(report.mantissa_arc.order_of_magnitude > 6.0);
}

#[test]
fn multithreaded_bit_invariance_across_all_parallel_kernels() {
    // Construct a deterministic V=5,000, E=25,000 graph exercising ALL parallel paths:
    // - Benford (> 16,384 chunk size)
    // - Structuring (>= 4,096 vertices, including a high-degree hub with > 32 band edges)
    // - Topological cycles (>= 1,024 vertices) & Temporal cycles/layering (>= 4,096 edges)
    // - PageRank & PPR (parallel CSC collapse + pull SpMV + block norms)
    // - FeatureMatrix assembly & standardized z-scores (with and without PPR seeds)
    // - Isolation Forest compact arena vs IsolationTree::path_length exact equivalence
    let n = 5_000_usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(2026_9999);
    let mut edges = Vec::with_capacity(25_100);
    let base_ts = 1_700_000_000_i64;

    // Plant high-degree hub (45 near-CTR fan-in transfers -> exercises `scan_vertex_windows_large`).
    for k in 0..45_usize {
        edges.push(IndexedTransaction {
            src: 100 + k,
            dst: 0,
            amount: 9_100.0 + 18.0 * (k as f64),
            timestamp: base_ts + 300 * (k as i64),
        });
    }
    // Plant small fan-out ring (5 transfers -> exercises `scan_vertex_windows_small`).
    for k in 0..5_usize {
        edges.push(IndexedTransaction {
            src: 1,
            dst: 200 + k,
            amount: 9_500.0 + 50.0 * (k as f64),
            timestamp: base_ts + 1_000 * (k as i64),
        });
    }
    // Plant temporal cycle 2->3->4->2 and 3-hop layering chain 5->6->7->8.
    edges.push(IndexedTransaction {
        src: 2,
        dst: 3,
        amount: 30_000.0,
        timestamp: base_ts + 10,
    });
    edges.push(IndexedTransaction {
        src: 3,
        dst: 4,
        amount: 28_500.0,
        timestamp: base_ts + 20,
    });
    edges.push(IndexedTransaction {
        src: 4,
        dst: 2,
        amount: 27_100.0,
        timestamp: base_ts + 30,
    });
    edges.push(IndexedTransaction {
        src: 5,
        dst: 6,
        amount: 50_000.0,
        timestamp: base_ts + 100,
    });
    edges.push(IndexedTransaction {
        src: 6,
        dst: 7,
        amount: 47_500.0,
        timestamp: base_ts + 200,
    });
    edges.push(IndexedTransaction {
        src: 7,
        dst: 8,
        amount: 45_125.0,
        timestamp: base_ts + 300,
    });

    for i in 0..25_000_usize {
        let src = rng.gen_range_usize(n).expect("src");
        let mut dst = rng.gen_range_usize(n).expect("dst");
        if dst == src {
            dst = (dst + 1) % n;
        }
        let amount = 10.0_f64.powf(1.0 + 4.0 * rng.next_f64());
        let ts = base_ts + ((i as i64) * 53) % (14 * 86_400);
        edges.push(IndexedTransaction {
            src,
            dst,
            amount,
            timestamp: ts,
        });
    }

    let graph =
        TransactionGraph::from_indexed_edges(n, &edges, GraphBuildOptions::default()).expect("g");

    // 1. Benford 1t vs 4t bit-identical.
    let ben_1 = BenfordAnalyzer::analyze_suite_with_threads(
        graph.all_amounts(),
        &BenfordConfig::default(),
        1,
    )
    .expect("ben1");
    let ben_4 = BenfordAnalyzer::analyze_suite_with_threads(
        graph.all_amounts(),
        &BenfordConfig::default(),
        4,
    )
    .expect("ben4");
    assert_eq!(ben_1, ben_4);

    // 2. Structuring 1t vs 4t bit-identical.
    let s_cfg = StructuringConfig::default();
    let str_1 = StructuringDetector::detect_with_threads(&graph, &s_cfg, 1).expect("str1");
    let str_4 = StructuringDetector::detect_with_threads(&graph, &s_cfg, 4).expect("str4");
    assert_eq!(str_1, str_4);
    assert!(str_1.fan_in_alerts.iter().any(|a| a.vertex == 0));
    assert!(str_1.fan_out_alerts.iter().any(|a| a.vertex == 1));

    // 3. Motifs (topological cycles, temporal cycles, layering) 1t vs 4t bit-identical.
    let topo_cfg = CycleConfig {
        mode: CycleMode::TopologicalSimple,
        min_length: 2,
        max_length: 3,
        ..CycleConfig::default()
    };
    let cyc_1 = MotifDetector::detect_cycles_with_threads(&graph, &topo_cfg, 1).expect("cyc1");
    let cyc_4 = MotifDetector::detect_cycles_with_threads(&graph, &topo_cfg, 4).expect("cyc4");
    assert_eq!(cyc_1, cyc_4);

    let temp_cfg = CycleConfig {
        mode: CycleMode::TemporalFlow,
        min_length: 2,
        max_length: 4,
        max_window_seconds: Some(3_600),
        min_amount: 10_000.0,
        ..CycleConfig::default()
    };
    let tc_1 = MotifDetector::detect_cycles_with_threads(&graph, &temp_cfg, 1).expect("tc1");
    let tc_4 = MotifDetector::detect_cycles_with_threads(&graph, &temp_cfg, 4).expect("tc4");
    assert_eq!(tc_1, tc_4);
    assert!(tc_1.total_cycles >= 1);

    let lay_cfg = LayeringConfig {
        min_hops: 3,
        max_hops: 5,
        min_initial_amount: 20_000.0,
        ..LayeringConfig::default()
    };
    let lay_1 =
        MotifDetector::detect_layering_chains_with_threads(&graph, &lay_cfg, 1).expect("lay1");
    let lay_4 =
        MotifDetector::detect_layering_chains_with_threads(&graph, &lay_cfg, 4).expect("lay4");
    assert_eq!(lay_1, lay_4);
    assert!(lay_1.total_chains >= 1);

    // 4. PageRank & PPR 1t vs 4t bit-identical (exercises parallel CSC build + pull SpMV).
    let pr_1 = PageRankSolver::pagerank(
        &graph,
        &PageRankConfig {
            num_threads: 1,
            ..PageRankConfig::default()
        },
    )
    .expect("pr1");
    let pr_4 = PageRankSolver::pagerank(
        &graph,
        &PageRankConfig {
            num_threads: 4,
            ..PageRankConfig::default()
        },
    )
    .expect("pr4");
    assert_eq!(pr_1.scores, pr_4.scores);

    let seeds = [PprSeed {
        vertex: 0,
        weight: 1.0,
    }];
    let ppr_1 = PageRankSolver::personalized_pagerank(
        &graph,
        &seeds,
        &PageRankConfig {
            num_threads: 1,
            ..PageRankConfig::default()
        },
    )
    .expect("ppr1");
    let ppr_4 = PageRankSolver::personalized_pagerank(
        &graph,
        &seeds,
        &PageRankConfig {
            num_threads: 4,
            ..PageRankConfig::default()
        },
    )
    .expect("ppr4");
    assert_eq!(ppr_1.scores, ppr_4.scores);

    // 5. FeatureMatrix assembly (with Benford D1 MAD fallback + standardization) 1t vs 4t bit-identical,
    // and exact match with `build_feature_matrix_from_reports`.
    let mut f_cfg_1 = FeaturePipelineConfig {
        standardize: true,
        min_tx_for_benford: 10,
        structuring: s_cfg,
        cycles: topo_cfg,
        layering: lay_cfg,
        pagerank: PageRankConfig {
            num_threads: 1,
            ..PageRankConfig::default()
        },
    };
    let fm_1 = AccountFeatureBuilder::build_feature_matrix(&graph, &[], &f_cfg_1).expect("fm1");
    f_cfg_1.pagerank.num_threads = 4;
    let fm_4 = AccountFeatureBuilder::build_feature_matrix(&graph, &[], &f_cfg_1).expect("fm4");
    assert_eq!(fm_1, fm_4);

    let fm_from_rep = AccountFeatureBuilder::build_feature_matrix_from_reports(
        &graph, &str_4, &cyc_4, &lay_4, &pr_4, None, &f_cfg_1,
    )
    .expect("fm_rep");
    assert_eq!(fm_4, fm_from_rep);

    // 6. Verify CompactForest matches tree-by-tree IsolationTree::path_length to machine epsilon.
    let forest = IsolationForest::fit(
        &fm_4,
        IForestConfig {
            num_trees: 64,
            subsample_size: 256,
            seed: 4242,
            num_threads: 4,
            ..IForestConfig::default()
        },
    )
    .expect("forest");
    let report = forest.score_matrix(&fm_4).expect("score");
    for row_idx in 0..25 {
        let row = fm_4.row(row_idx).expect("row");
        let mut h_sum = NeumaierSum::new();
        for tree in forest.trees() {
            h_sum.add(
                tree.path_length(row, HarmonicMode::EulerMascheroni)
                    .expect("pl"),
            );
        }
        let expected_h = h_sum.total() / (forest.trees().len() as f64);
        let expected_s = (-expected_h / forest.c_psi()).exp2();
        assert!((report.mean_path_lengths[row_idx] - expected_h).abs() < 1.0e-14);
        assert!((report.scores[row_idx] - expected_s).abs() < 1.0e-14);
    }
}

#[test]
fn audit_regression_subnormal_l2_norm_and_extreme_tail_quantiles() {
    // 1. Subnormal l2_norm must not overflow 1.0 / scale into NaN or +inf.
    let sub_pair = [1.0e-315_f64, 1.0e-315_f64];
    let n_pair = l2_norm(&sub_pair);
    let expected_pair = 1.0e-315_f64 * std::f64::consts::SQRT_2;
    assert!(n_pair.is_finite() && (n_pair - expected_pair).abs() <= 1.0e-322);

    let sub_with_zero = [1.0e-315_f64, 0.0_f64, 0.0, 0.0];
    let n_zero = l2_norm(&sub_with_zero);
    assert!(n_zero.is_finite() && (n_zero - 1.0e-315_f64).abs() <= 1.0e-322);

    // 2. Small chi-square quantiles (x << 1) must converge to relative accuracy < 1e-12.
    for &(df, p) in &[
        (1, 1.0e-10),
        (1, 1.0e-8),
        (1, 1.0e-6),
        (2, 1.0e-10),
        (8, 1.0e-12),
    ] {
        let q = chi2_inv_cdf(p, df).expect("small chi2_inv_cdf");
        assert!(q > 0.0 && q.is_finite());
        let cdf_back = chi2_cdf(q, df).expect("chi2_cdf");
        let rel_err = (cdf_back - p).abs() / p;
        assert!(
            rel_err < 1.0e-11,
            "df={df}, p={p:.3e}: q={q:.6e}, cdf_back={cdf_back:.6e}, rel_err={rel_err:.3e}"
        );
    }

    // 3. Upper-tail normal_inv_cdf near p -> 1 must retain full symmetry with exact q = 1.0 - p.
    for &tail in &[1.0e-6, 1.0e-10, 1.0e-14, 1.0e-15] {
        let p = 1.0 - tail;
        let exact_q = 1.0 - p;
        let z = normal_inv_cdf(p).expect("upper normal_inv_cdf");
        let z_lo = normal_inv_cdf(exact_q).expect("lower normal_inv_cdf");
        assert!(
            (z + z_lo).abs() < 1.0e-14,
            "tail={tail:.1e} (exact_q={exact_q:.17e}): z={z:.15}, -z_lo={:.15}",
            -z_lo
        );
    }
}
