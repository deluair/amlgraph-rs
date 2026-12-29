//! Zero-dependency production command-line interface for `amlgraph-core`.

#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use amlgraph_core::benford::{
    BenfordAnalyzer, BenfordConfig, BenfordSuiteReport, BenfordTestResult,
};
use amlgraph_core::error::{AmlgraphError, Result};
use amlgraph_core::features::{AccountFeatureBuilder, FeaturePipelineConfig};
use amlgraph_core::graph::{GraphBuildOptions, IndexedTransaction, TransactionGraph};
use amlgraph_core::iforest::{
    AnomalyReport, FeatureMatrix, HarmonicMode, IForestConfig, IsolationForest,
};
use amlgraph_core::io::{
    inspect_csv_headers, read_cms_open_payments_csv, read_feature_matrix_csv, read_numeric_column,
    read_transaction_graph_csv, write_json_file, JsonValue,
};
use amlgraph_core::linalg::{l1_norm, WelfordStats};
use amlgraph_core::motifs::{
    CycleConfig, CycleMode, CycleReport, LayeringConfig, LayeringReport, MotifDetector,
};
use amlgraph_core::pagerank::{
    DanglingPolicy, EdgeWeightMode, PageRankConfig, PageRankResult, PageRankSolver, PprSeed,
    PreparedPageRankGraph,
};
use amlgraph_core::rng::Xoshiro256PlusPlus;
use amlgraph_core::structuring::{
    StructuringAlert, StructuringConfig, StructuringDetector, StructuringReport,
};

const USAGE: &str = "\
amlgraph — Bank Payment Graph Analytics & Financial Forensics (Pure Base Rust)

USAGE:
    amlgraph <COMMAND> [OPTIONS]

PRODUCTION COMMANDS:
    estimate     Run full AML estimator suite on a payment graph, CMS Open Payments, or FDIC CSV
                 Options: --input <csv> [--output <json>] [--threads <n>] [--trees <T>]
                          [--src <col>] [--dst <col>] [--amount <col>] [--timestamp <col>]
                          [--column <col>] [--seeds <acct[:w],...>] [--max-results <N>] [--top <k>]
    parity       Run exact untruncated parity verification suite and emit full machine-readable JSON
                 Options: --input <csv> [--output <json>] [--threads <n>] [--column <col>]
                          [--src <col>] [--dst <col>] [--amount <col>] [--timestamp <col>]
                          [--seeds <acct[:w],...>] [--damping <f64>] [--tol <f64>]
                          [--weights amount|multi|simple] [--dangling personalization|uniform]
                          [--max-length <L>] [--max-hops <K>] [--trees <T>] [--seed <u64>]
    bench        Run cold + warm end-to-end timing benchmark and print median ms + key estimates
                 Options: --input <csv|synthetic> [--runs <3>] [--warmup <0>] [--threads <n>]
                          [--output <json>] [--trees <200>] [--vertices <100000>] [--edges <1000000>]
                          [--temporal-cycles] [--canonical-seed-zero]
    demo         Run self-contained synthetic bank payment network AML showcase and print summary
                 Options: [--threads <n>] [--trees <200>] [--output <json>]

SPECIALIZED COMMANDS:
    benford      Run Benford's Law D1/D2/D12 chi2, Nigrini MAD, and Mantissa Arc forensics
                 Options: --input <csv> --column <col> [--min-value <f64>] [--abs] [--threads <n>] [--output <json>]
    structuring  Detect exact O(V+E) fan-in/fan-out structuring motifs near the CTR threshold
                 Options: --input <csv> [--src <col>] [--dst <col>] [--amount <col>] [--timestamp <col>]
                          [--min-amount <f64>] [--max-amount <f64>] [--window <sec>] [--min-tx <n>]
                          [--min-cp <k>] [--top <k>] [--threads <n>] [--output <json>]
    motifs       Detect bounded-length elementary cycles and temporal layering chains
                 Options: --input <csv> [--src <col>] [--dst <col>] [--amount <col>] [--timestamp <col>]
                          [--mode topological|temporal] [--max-length <L>] [--max-hops <K>]
                          [--max-results <N>] [--threads <n>] [--output <json>]
    pagerank     Compute global PageRank on a directed weighted payment multigraph
                 Options: --input <csv> [--src <col>] [--dst <col>] [--amount <col>] [--timestamp <col>]
                          [--damping <f64>] [--tol <f64>] [--weights amount|multi|simple]
                          [--top <k>] [--threads <n>] [--output <json>]
    ppr          Propagate Personalized PageRank risk from flagged seed accounts
                 Options: --input <csv> --seeds <acct[:w],...> [--src <col>] [--dst <col>] [--amount <col>]
                          [--damping <f64>] [--tol <f64>] [--dangling personalization|uniform]
                          [--top <k>] [--threads <n>] [--output <json>]
    iforest      Score tabular CSV numeric columns using multi-threaded Isolation Forest
                 Options: --input <csv> --columns <c1,c2,...> [--trees <T>] [--subsample <psi>]
                          [--seed <u64>] [--contamination <eta>] [--exact-harmonic]
                          [--top <k>] [--threads <n>] [--output <json>]
    pipeline     Run end-to-end AML graph feature extraction + Isolation Forest scoring
                 Options: --input <csv> [--src <col>] [--dst <col>] [--amount <col>] [--timestamp <col>]
                          [--seeds <acct[:w],...>] [--trees <T>] [--standardize] [--top <k>]
                          [--threads <n>] [--output <json>]
    version      Print crate version metadata as JSON
    help         Show this help message
";

fn main() -> ExitCode {
    match run(env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Vec<String>) -> Result<()> {
    let Some(cmd) = args.first().map(String::as_str) else {
        print!("{USAGE}");
        return Ok(());
    };
    let rest = &args[1..];

    if matches!(cmd, "help" | "-h" | "--help") {
        print!("{USAGE}");
        return Ok(());
    }

    if cmd == "demo" {
        return cmd_demo(rest);
    }

    let json = match cmd {
        "version" | "-V" | "--version" => JsonValue::Object(vec![
            ("name".to_string(), JsonValue::Str("amlgraph".to_string())),
            (
                "version".to_string(),
                JsonValue::Str(env!("CARGO_PKG_VERSION").to_string()),
            ),
            ("dependencies".to_string(), JsonValue::UInt(0)),
        ]),
        "estimate" => cmd_estimate(rest)?,
        "parity" => cmd_parity(rest)?,
        "bench" => cmd_bench(rest)?,
        "benford" => cmd_benford(rest)?,
        "structuring" => cmd_structuring(rest)?,
        "motifs" => cmd_motifs(rest)?,
        "pagerank" => cmd_pagerank(rest)?,
        "ppr" => cmd_ppr(rest)?,
        "iforest" => cmd_iforest(rest)?,
        "pipeline" => cmd_pipeline(rest)?,
        other => {
            return Err(AmlgraphError::invalid_param(
                "command",
                format!("unknown subcommand `{other}` (run `amlgraph help` for usage)"),
            ));
        }
    };

    if let Some(out_path) = get_opt(rest, "--output")? {
        write_json_file(out_path, &json, 2)?;
    }
    println!("{}", json.to_pretty_string(2)?);
    Ok(())
}

fn get_opt<'a>(args: &'a [String], flag: &str) -> Result<Option<&'a str>> {
    let mut i = 0_usize;
    while i < args.len() {
        if args[i] == flag {
            let val = args.get(i + 1).ok_or_else(|| {
                AmlgraphError::invalid_param(flag, format!("missing value for `{flag}`"))
            })?;
            return Ok(Some(val.as_str()));
        }
        i += 1;
    }
    Ok(None)
}

fn require_opt<'a>(args: &'a [String], flag: &str) -> Result<&'a str> {
    get_opt(args, flag)?.ok_or_else(|| {
        AmlgraphError::invalid_param(flag, format!("required option `{flag}` was not provided"))
    })
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_f64_opt(args: &[String], flag: &str, default: f64) -> Result<f64> {
    match get_opt(args, flag)? {
        Some(raw) => raw.parse::<f64>().map_err(|_| {
            AmlgraphError::invalid_param(flag, format!("failed to parse `{raw}` as f64"))
        }),
        None => Ok(default),
    }
}

fn parse_usize_opt(args: &[String], flag: &str, default: usize) -> Result<usize> {
    match get_opt(args, flag)? {
        Some(raw) => raw.parse::<usize>().map_err(|_| {
            AmlgraphError::invalid_param(flag, format!("failed to parse `{raw}` as usize"))
        }),
        None => Ok(default),
    }
}

fn parse_i64_opt(args: &[String], flag: &str, default: i64) -> Result<i64> {
    match get_opt(args, flag)? {
        Some(raw) => raw.parse::<i64>().map_err(|_| {
            AmlgraphError::invalid_param(flag, format!("failed to parse `{raw}` as i64"))
        }),
        None => Ok(default),
    }
}

fn parse_u64_opt(args: &[String], flag: &str, default: u64) -> Result<u64> {
    match get_opt(args, flag)? {
        Some(raw) => raw.parse::<u64>().map_err(|_| {
            AmlgraphError::invalid_param(flag, format!("failed to parse `{raw}` as u64"))
        }),
        None => Ok(default),
    }
}

fn effective_threads(requested: usize) -> usize {
    if requested == 0 {
        thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    } else {
        requested
    }
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1_000.0
}

fn load_graph(args: &[String]) -> Result<TransactionGraph> {
    let input = require_opt(args, "--input")?;
    let src_col = get_opt(args, "--src")?.unwrap_or("src");
    let dst_col = get_opt(args, "--dst")?.unwrap_or("dst");
    let amt_col = get_opt(args, "--amount")?.unwrap_or("amount");
    let ts_col = get_opt(args, "--timestamp")?;
    read_transaction_graph_csv(
        input,
        src_col,
        dst_col,
        amt_col,
        ts_col,
        false,
        GraphBuildOptions::default(),
    )
}

fn parse_seeds(graph: &TransactionGraph, raw: &str) -> Result<Vec<PprSeed>> {
    let mut seeds = Vec::new();
    for entry in raw.split(',') {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (acct, weight) = match trimmed.split_once(':') {
            Some((a, w_str)) => {
                let w = w_str.trim().parse::<f64>().map_err(|_| {
                    AmlgraphError::invalid_param(
                        "--seeds",
                        format!("invalid seed weight `{w_str}`"),
                    )
                })?;
                (a.trim(), w)
            }
            None => (trimmed, 1.0),
        };
        let vertex = graph
            .vertex_id(acct)
            .ok_or_else(|| AmlgraphError::UnknownAccount {
                account_id: acct.to_string(),
            })?;
        seeds.push(PprSeed { vertex, weight });
    }
    Ok(seeds)
}

/// Detected schema kind for automatic CSV ingestion in `estimate`, `parity`, and `bench`.
enum LoadedDataset {
    Graph {
        mode: String,
        amounts: Vec<f64>,
        graph: Box<TransactionGraph>,
    },
    Tabular {
        mode: String,
        benford_column: String,
        amounts: Vec<f64>,
        feature_matrix: Option<FeatureMatrix>,
    },
}

fn detect_header<'a>(headers: &'a [String], candidates: &[&str]) -> Option<&'a str> {
    for &cand in candidates {
        if let Some(found) = headers.iter().find(|h| h.trim() == cand) {
            return Some(found.trim());
        }
    }
    None
}

fn load_auto_dataset(
    input: &str,
    args: &[String],
    force_column_only: bool,
) -> Result<LoadedDataset> {
    let headers = inspect_csv_headers(input)?;

    if force_column_only {
        if let Some(col) = get_opt(args, "--column")? {
            let amounts = read_numeric_column(input, col, false)?;
            return Ok(LoadedDataset::Tabular {
                mode: "numeric_column".to_string(),
                benford_column: col.to_string(),
                amounts,
                feature_matrix: None,
            });
        }
    }

    let has_explicit_graph_opts = get_opt(args, "--src")?.is_some()
        || get_opt(args, "--dst")?.is_some()
        || get_opt(args, "--amount")?.is_some();

    let src_col = get_opt(args, "--src")?.or_else(|| {
        detect_header(
            &headers,
            &[
                "src",
                "src_account",
                "source",
                "from",
                "originator",
                "sender",
            ],
        )
    });
    let dst_col = get_opt(args, "--dst")?.or_else(|| {
        detect_header(
            &headers,
            &[
                "dst",
                "dst_account",
                "target",
                "to",
                "beneficiary",
                "receiver",
            ],
        )
    });
    let amt_col = get_opt(args, "--amount")?.or_else(|| {
        detect_header(
            &headers,
            &["amount", "amount_usd", "value", "payment_amount"],
        )
    });
    let ts_col = get_opt(args, "--timestamp")?.or_else(|| {
        detect_header(
            &headers,
            &["timestamp", "ts", "date", "date_of_payment", "time"],
        )
    });

    if let (Some(sc), Some(dc), Some(ac)) = (src_col, dst_col, amt_col) {
        let graph = read_transaction_graph_csv(
            input,
            sc,
            dc,
            ac,
            ts_col,
            false,
            GraphBuildOptions::default(),
        )?;
        let amounts = graph.all_amounts().to_vec();
        return Ok(LoadedDataset::Graph {
            mode: "transaction_graph".to_string(),
            amounts,
            graph: Box::new(graph),
        });
    }

    if has_explicit_graph_opts {
        return Err(AmlgraphError::invalid_param(
            "--input",
            "explicit graph column flags provided, but one of src/dst/amount columns was missing",
        ));
    }

    // Real CMS Open Payments schema (`manufacturer_id` + `amount_usd`).
    if detect_header(&headers, &["manufacturer_id"]).is_some()
        && detect_header(&headers, &["amount_usd"]).is_some()
    {
        let (amounts, graph) = read_cms_open_payments_csv(input, GraphBuildOptions::default())?;
        return Ok(LoadedDataset::Graph {
            mode: "cms_open_payments".to_string(),
            amounts,
            graph: Box::new(graph),
        });
    }

    // Real FDIC Call Reports schema (`idrssd` + `total_assets`).
    if detect_header(&headers, &["idrssd"]).is_some()
        && detect_header(&headers, &["total_assets"]).is_some()
    {
        let benford_col = get_opt(args, "--column")?.unwrap_or("total_assets");
        let amounts = read_numeric_column(input, benford_col, false)?;
        let candidate_cols = [
            "total_assets",
            "total_deposits",
            "total_equity",
            "total_loans_net",
            "tier1_capital",
            "total_rbc_ratio_pct",
            "tier1_leverage_ratio_pct",
            "net_income",
            "interest_income",
            "interest_expense",
        ];
        let feature_cols: Vec<&str> = candidate_cols
            .iter()
            .copied()
            .filter(|c| headers.iter().any(|h| h.trim() == *c))
            .collect();
        let feature_matrix = if feature_cols.len() >= 2 {
            let fm = read_feature_matrix_csv(input, &feature_cols, false)?;
            if fm.num_rows() >= 2 {
                Some(fm)
            } else {
                None
            }
        } else {
            None
        };
        return Ok(LoadedDataset::Tabular {
            mode: "fdic_call_reports".to_string(),
            benford_column: benford_col.to_string(),
            amounts,
            feature_matrix,
        });
    }

    // Generic numeric / Benford CSV fallback.
    let benford_col = get_opt(args, "--column")?
        .or(amt_col)
        .or_else(|| headers.first().map(|h| h.trim()))
        .ok_or_else(|| AmlgraphError::EmptyInput {
            context: input.to_string(),
        })?;
    let amounts = read_numeric_column(input, benford_col, false)?;
    Ok(LoadedDataset::Tabular {
        mode: "numeric_column".to_string(),
        benford_column: benford_col.to_string(),
        amounts,
        feature_matrix: None,
    })
}

/// Deterministic synthetic bank payment graph generator with planted AML motifs.
fn generate_synthetic_aml_graph(
    num_vertices: usize,
    num_edges: usize,
    seed: u64,
) -> Result<(TransactionGraph, Vec<PprSeed>)> {
    if num_vertices < 32 {
        return Err(AmlgraphError::invalid_param(
            "--vertices",
            "synthetic graph requires at least 32 vertices",
        ));
    }
    if num_edges < 64 {
        return Err(AmlgraphError::invalid_param(
            "--edges",
            "synthetic graph requires at least 64 edges",
        ));
    }

    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut edges = Vec::with_capacity(num_edges);
    let base_ts = 1_735_689_600_i64; // 2025-01-01T00:00:00Z

    // 1. Plant 2 Fan-In smurfing hubs (vertices 0 and 1, 5 distinct mules each within 12h).
    for hub in 0..2_usize {
        for k in 0..5_usize {
            let mule = 10 + hub * 6 + k;
            let amt = 9_200.0 + 150.0 * (k as f64) + 25.0 * (hub as f64);
            edges.push(IndexedTransaction {
                src: mule,
                dst: hub,
                amount: amt,
                timestamp: base_ts + 3_600 * (k as i64) + 600 * (hub as i64),
            });
        }
    }

    // 2. Plant 2 Fan-Out smurfing hubs (vertices 2 and 3, 5 distinct recipients each within 10h).
    for hub in 2..4_usize {
        for k in 0..5_usize {
            let rec = 22 + (hub - 2) * 6 + k;
            let amt = 9_100.0 + 160.0 * (k as f64);
            edges.push(IndexedTransaction {
                src: hub,
                dst: rec,
                amount: amt,
                timestamp: base_ts + 86_400 + 3_000 * (k as i64),
            });
        }
    }

    // 3. Plant wash-trading elementary cycles: 3-cycle (4->5->6->4) and 4-cycle (7->8->9->4->7).
    let cycle_ts = base_ts + 172_800;
    let cyc3 = [
        (4, 5, 25_000.0, 0),
        (5, 6, 24_250.0, 1_200),
        (6, 4, 23_500.0, 2_400),
    ];
    for (s, d, a, dt) in cyc3 {
        edges.push(IndexedTransaction {
            src: s,
            dst: d,
            amount: a,
            timestamp: cycle_ts + dt,
        });
    }
    let cyc4 = [
        (7, 8, 30_000.0, 3_600),
        (8, 9, 29_100.0, 4_800),
        (9, 4, 28_200.0, 6_000),
        (4, 7, 27_350.0, 7_200),
    ];
    for (s, d, a, dt) in cyc4 {
        edges.push(IndexedTransaction {
            src: s,
            dst: d,
            amount: a,
            timestamp: cycle_ts + dt,
        });
    }

    // 4. Plant a 4-hop temporal pass-through layering chain on dedicated vertices.
    if num_vertices >= 40 {
        let lay_ts = base_ts + 259_200;
        let lay = [
            (34, 35, 50_000.0, 0),
            (35, 36, 48_000.0, 1_800),
            (36, 37, 46_080.0, 3_600),
            (37, 38, 44_236.8, 5_400),
        ];
        for (s, d, a, dt) in lay {
            edges.push(IndexedTransaction {
                src: s,
                dst: d,
                amount: a,
                timestamp: lay_ts + dt,
            });
        }
    }

    // 5. Fill remaining edges with Benford-conforming log-uniform commercial payments.
    let remaining = num_edges.saturating_sub(edges.len());
    for i in 0..remaining {
        let src = rng.gen_range_usize(num_vertices)?;
        let mut dst = rng.gen_range_usize(num_vertices)?;
        if dst == src {
            dst = (dst + 1) % num_vertices;
        }
        // Log-uniform over [$10, $100,000) -> exact theoretical Benford baseline.
        let amount = 10.0_f64.powf(1.0 + 4.0 * rng.next_f64());
        let ts = base_ts + ((i as i64) * 37) % (30 * 86_400);
        edges.push(IndexedTransaction {
            src,
            dst,
            amount,
            timestamp: ts,
        });
    }

    let graph =
        TransactionGraph::from_indexed_edges(num_vertices, &edges, GraphBuildOptions::default())?;
    let seeds = vec![
        PprSeed {
            vertex: 0,
            weight: 1.0,
        },
        PprSeed {
            vertex: 1,
            weight: 1.0,
        },
    ];
    Ok((graph, seeds))
}

struct GraphSuiteOutput {
    benford: BenfordSuiteReport,
    structuring: StructuringReport,
    topo_cycles: CycleReport,
    temp_cycles: Option<CycleReport>,
    layering: LayeringReport,
    pagerank: PageRankResult,
    ppr: PageRankResult,
    ppr_seeds: Vec<PprSeed>,
    iforest: IsolationForest,
    anomaly_report: AnomalyReport,
    timings: StageTimings,
}

#[derive(Debug, Clone, Copy, Default)]
struct StageTimings {
    benford_ms: f64,
    structuring_ms: f64,
    motifs_ms: f64,
    pagerank_ms: f64,
    ppr_ms: f64,
    features_ms: f64,
    iforest_fit_ms: f64,
    iforest_score_ms: f64,
    total_compute_ms: f64,
}

impl StageTimings {
    fn to_json(self) -> JsonValue {
        JsonValue::Object(vec![
            ("benford_ms".to_string(), JsonValue::Float(self.benford_ms)),
            (
                "structuring_ms".to_string(),
                JsonValue::Float(self.structuring_ms),
            ),
            ("motifs_ms".to_string(), JsonValue::Float(self.motifs_ms)),
            (
                "pagerank_ms".to_string(),
                JsonValue::Float(self.pagerank_ms),
            ),
            ("ppr_ms".to_string(), JsonValue::Float(self.ppr_ms)),
            (
                "features_ms".to_string(),
                JsonValue::Float(self.features_ms),
            ),
            (
                "iforest_fit_ms".to_string(),
                JsonValue::Float(self.iforest_fit_ms),
            ),
            (
                "iforest_score_ms".to_string(),
                JsonValue::Float(self.iforest_score_ms),
            ),
            (
                "total_compute_ms".to_string(),
                JsonValue::Float(self.total_compute_ms),
            ),
        ])
    }
}

struct GraphSuiteParams {
    threads: usize,
    structuring_cfg: StructuringConfig,
    topo_cycle_cfg: CycleConfig,
    temp_cycle_cfg: Option<CycleConfig>,
    layering_cfg: LayeringConfig,
    pagerank_cfg: PageRankConfig,
    iforest_cfg: IForestConfig,
    standardize_features: bool,
    explicit_seeds: Option<Vec<PprSeed>>,
    canonical_seed_zero: bool,
}

fn run_graph_suite(
    graph: &TransactionGraph,
    amounts: &[f64],
    params: &GraphSuiteParams,
) -> Result<GraphSuiteOutput> {
    let t_total = Instant::now();

    let t0 = Instant::now();
    let benford = BenfordAnalyzer::analyze_suite_with_threads(
        amounts,
        &BenfordConfig::default(),
        params.threads,
    )?;
    let benford_ms = elapsed_ms(t0);

    let t1 = Instant::now();
    let structuring =
        StructuringDetector::detect_with_threads(graph, &params.structuring_cfg, params.threads)?;
    let structuring_ms = elapsed_ms(t1);

    let t2 = Instant::now();
    let topo_cycles =
        MotifDetector::detect_cycles_with_threads(graph, &params.topo_cycle_cfg, params.threads)?;
    let temp_cycles = match params.temp_cycle_cfg {
        Some(ref tc_cfg) => Some(MotifDetector::detect_cycles_with_threads(
            graph,
            tc_cfg,
            params.threads,
        )?),
        None => None,
    };
    let layering = MotifDetector::detect_layering_chains_with_threads(
        graph,
        &params.layering_cfg,
        params.threads,
    )?;
    let motifs_ms = elapsed_ms(t2);

    let t3 = Instant::now();
    let prepared_pr = PreparedPageRankGraph::prepare(
        graph,
        params.pagerank_cfg.weight_mode,
        params.pagerank_cfg.num_threads,
    )?;
    let pagerank = prepared_pr.pagerank(&params.pagerank_cfg)?;
    let pagerank_ms = elapsed_ms(t3);

    let ppr_seeds = if let Some(ref seeds) = params.explicit_seeds {
        seeds.clone()
    } else if params.canonical_seed_zero {
        vec![PprSeed {
            vertex: 0,
            weight: 1.0,
        }]
    } else {
        let mut auto_seeds = Vec::new();
        for alert in structuring.fan_in_alerts.iter().take(3) {
            auto_seeds.push(PprSeed {
                vertex: alert.vertex,
                weight: alert.intensity_score.max(1.0),
            });
        }
        if auto_seeds.is_empty() {
            for alert in structuring.fan_out_alerts.iter().take(3) {
                auto_seeds.push(PprSeed {
                    vertex: alert.vertex,
                    weight: alert.intensity_score.max(1.0),
                });
            }
        }
        if auto_seeds.is_empty() {
            let seed_v = pagerank.argmax().map(|(v, _)| v).unwrap_or(0);
            auto_seeds.push(PprSeed {
                vertex: seed_v,
                weight: 1.0,
            });
        }
        auto_seeds
    };

    let t4 = Instant::now();
    let ppr = prepared_pr.personalized_pagerank(&ppr_seeds, &params.pagerank_cfg)?;
    let ppr_ms = elapsed_ms(t4);

    let t5 = Instant::now();
    let feat_cfg = FeaturePipelineConfig {
        standardize: params.standardize_features,
        structuring: params.structuring_cfg,
        cycles: params.topo_cycle_cfg,
        layering: params.layering_cfg,
        pagerank: params.pagerank_cfg,
        ..FeaturePipelineConfig::default()
    };
    let feature_matrix = AccountFeatureBuilder::build_feature_matrix_from_reports(
        graph,
        &structuring,
        &topo_cycles,
        &layering,
        &pagerank,
        Some(&ppr),
        &feat_cfg,
    )?;
    let features_ms = elapsed_ms(t5);

    let t6 = Instant::now();
    let iforest = IsolationForest::fit(&feature_matrix, params.iforest_cfg)?;
    let iforest_fit_ms = elapsed_ms(t6);

    let t7 = Instant::now();
    let anomaly_report = iforest.score_matrix(&feature_matrix)?;
    let iforest_score_ms = elapsed_ms(t7);

    let total_compute_ms = elapsed_ms(t_total);

    Ok(GraphSuiteOutput {
        benford,
        structuring,
        topo_cycles,
        temp_cycles,
        layering,
        pagerank,
        ppr,
        ppr_seeds,
        iforest,
        anomaly_report,
        timings: StageTimings {
            benford_ms,
            structuring_ms,
            motifs_ms,
            pagerank_ms,
            ppr_ms,
            features_ms,
            iforest_fit_ms,
            iforest_score_ms,
            total_compute_ms,
        },
    })
}

fn benford_result_json(res: &BenfordTestResult, include_all_digits: bool) -> JsonValue {
    let mut entries = vec![
        ("n_valid".to_string(), JsonValue::UInt(res.n_valid)),
        (
            "degrees_of_freedom".to_string(),
            JsonValue::UInt(res.degrees_of_freedom as u64),
        ),
        ("chi2_stat".to_string(), JsonValue::Float(res.chi2_stat)),
        ("chi2_pvalue".to_string(), JsonValue::Float(res.chi2_pvalue)),
        ("g_stat".to_string(), JsonValue::Float(res.g_stat)),
        ("g_pvalue".to_string(), JsonValue::Float(res.g_pvalue)),
        ("mad".to_string(), JsonValue::Float(res.mad)),
        (
            "conformity".to_string(),
            JsonValue::Str(res.conformity.to_string()),
        ),
    ];

    let map_digit = |d: &amlgraph_core::DigitStat| {
        JsonValue::Object(vec![
            ("digit".to_string(), JsonValue::UInt(u64::from(d.digit))),
            (
                "observed_count".to_string(),
                JsonValue::UInt(d.observed_count),
            ),
            (
                "expected_count".to_string(),
                JsonValue::Float(d.expected_count),
            ),
            (
                "observed_prop".to_string(),
                JsonValue::Float(d.observed_prop),
            ),
            (
                "expected_prop".to_string(),
                JsonValue::Float(d.expected_prop),
            ),
            ("deviation".to_string(), JsonValue::Float(d.deviation)),
            ("z_statistic".to_string(), JsonValue::Float(d.z_statistic)),
            ("z_pvalue".to_string(), JsonValue::Float(d.z_pvalue)),
        ])
    };

    if include_all_digits {
        entries.push((
            "digits".to_string(),
            JsonValue::Array(res.digits.iter().map(map_digit).collect()),
        ));
    } else {
        let mut top_z = res.digits.clone();
        top_z.sort_by(|a, b| {
            b.z_statistic
                .total_cmp(&a.z_statistic)
                .then_with(|| a.digit.cmp(&b.digit))
        });
        top_z.truncate(5);
        entries.push((
            "top_z_digits".to_string(),
            JsonValue::Array(top_z.iter().map(map_digit).collect()),
        ));
    }

    JsonValue::Object(entries)
}

fn benford_suite_json(report: &BenfordSuiteReport, include_all_digits: bool) -> JsonValue {
    JsonValue::Object(vec![
        (
            "total_input".to_string(),
            JsonValue::UInt(report.total_input as u64),
        ),
        (
            "used_count".to_string(),
            JsonValue::UInt(report.used_count as u64),
        ),
        (
            "excluded_non_finite".to_string(),
            JsonValue::UInt(report.excluded_non_finite as u64),
        ),
        (
            "excluded_non_positive".to_string(),
            JsonValue::UInt(report.excluded_non_positive as u64),
        ),
        (
            "excluded_below_min".to_string(),
            JsonValue::UInt(report.excluded_below_min as u64),
        ),
        (
            "first_digit".to_string(),
            benford_result_json(&report.first_digit, include_all_digits),
        ),
        (
            "second_digit".to_string(),
            benford_result_json(&report.second_digit, include_all_digits),
        ),
        (
            "first_two_digits".to_string(),
            benford_result_json(&report.first_two_digits, include_all_digits),
        ),
        (
            "mantissa_arc".to_string(),
            JsonValue::Object(vec![
                (
                    "n_valid".to_string(),
                    JsonValue::UInt(report.mantissa_arc.n_valid),
                ),
                (
                    "mean_cos".to_string(),
                    JsonValue::Float(report.mantissa_arc.mean_cos),
                ),
                (
                    "mean_sin".to_string(),
                    JsonValue::Float(report.mantissa_arc.mean_sin),
                ),
                (
                    "l2_stat".to_string(),
                    JsonValue::Float(report.mantissa_arc.l2_stat),
                ),
                (
                    "rayleigh_pvalue".to_string(),
                    JsonValue::Float(report.mantissa_arc.rayleigh_pvalue),
                ),
                (
                    "mean_mantissa".to_string(),
                    JsonValue::Float(report.mantissa_arc.mean_mantissa),
                ),
                (
                    "variance_mantissa".to_string(),
                    JsonValue::Float(report.mantissa_arc.variance_mantissa),
                ),
                (
                    "order_of_magnitude".to_string(),
                    JsonValue::Float(report.mantissa_arc.order_of_magnitude),
                ),
            ]),
        ),
    ])
}

fn alerts_to_json(
    graph: &TransactionGraph,
    alerts: &[StructuringAlert],
    limit: usize,
) -> JsonValue {
    JsonValue::Array(
        alerts
            .iter()
            .take(limit)
            .map(|a| {
                JsonValue::Object(vec![
                    (
                        "account".to_string(),
                        JsonValue::Str(graph.account_id(a.vertex).unwrap_or("unknown").to_string()),
                    ),
                    ("vertex".to_string(), JsonValue::UInt(a.vertex as u64)),
                    ("tx_count".to_string(), JsonValue::UInt(a.tx_count as u64)),
                    (
                        "distinct_counterparties".to_string(),
                        JsonValue::UInt(a.distinct_counterparties as u64),
                    ),
                    ("total_amount".to_string(), JsonValue::Float(a.total_amount)),
                    ("mean_amount".to_string(), JsonValue::Float(a.mean_amount)),
                    (
                        "intensity_score".to_string(),
                        JsonValue::Float(a.intensity_score),
                    ),
                    (
                        "total_qualifying_edges".to_string(),
                        JsonValue::UInt(a.total_qualifying_edges as u64),
                    ),
                    ("window_start".to_string(), JsonValue::Int(a.window_start)),
                    ("window_end".to_string(), JsonValue::Int(a.window_end)),
                ])
            })
            .collect(),
    )
}

fn graph_summary_json(graph: &TransactionGraph) -> Result<JsonValue> {
    let s = graph.summary()?;
    Ok(JsonValue::Object(vec![
        (
            "num_vertices".to_string(),
            JsonValue::UInt(s.num_vertices as u64),
        ),
        ("num_edges".to_string(), JsonValue::UInt(s.num_edges as u64)),
        (
            "num_dangling".to_string(),
            JsonValue::UInt(s.num_dangling as u64),
        ),
        (
            "num_self_loops".to_string(),
            JsonValue::UInt(s.num_self_loops as u64),
        ),
        ("total_volume".to_string(), JsonValue::Float(s.total_volume)),
        (
            "min_timestamp".to_string(),
            match s.min_timestamp {
                Some(t) => JsonValue::Int(t),
                None => JsonValue::Null,
            },
        ),
        (
            "max_timestamp".to_string(),
            match s.max_timestamp {
                Some(t) => JsonValue::Int(t),
                None => JsonValue::Null,
            },
        ),
    ]))
}

fn pagerank_to_json(
    graph: &TransactionGraph,
    res: &PageRankResult,
    top: usize,
    include_full_scores: bool,
) -> JsonValue {
    let sum_scores = l1_norm(&res.scores);
    let mut entries = vec![
        (
            "num_vertices".to_string(),
            JsonValue::UInt(graph.num_vertices() as u64),
        ),
        (
            "num_edges".to_string(),
            JsonValue::UInt(graph.num_edges() as u64),
        ),
        (
            "iterations".to_string(),
            JsonValue::UInt(res.iterations as u64),
        ),
        ("converged".to_string(), JsonValue::Bool(res.converged)),
        ("residual_l1".to_string(), JsonValue::Float(res.residual_l1)),
        (
            "error_bound_l1".to_string(),
            JsonValue::Float(res.error_bound_l1),
        ),
        (
            "dangling_mass".to_string(),
            JsonValue::Float(res.dangling_mass),
        ),
        ("sum_scores".to_string(), JsonValue::Float(sum_scores)),
        (
            "top_accounts".to_string(),
            JsonValue::Array(
                res.top_k(top)
                    .into_iter()
                    .map(|(v, score)| {
                        JsonValue::Object(vec![
                            (
                                "account".to_string(),
                                JsonValue::Str(
                                    graph.account_id(v).unwrap_or("unknown").to_string(),
                                ),
                            ),
                            ("vertex".to_string(), JsonValue::UInt(v as u64)),
                            ("score".to_string(), JsonValue::Float(score)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ];

    if include_full_scores {
        entries.push((
            "scores".to_string(),
            JsonValue::Array(res.scores.iter().copied().map(JsonValue::Float).collect()),
        ));
    }

    JsonValue::Object(entries)
}

fn iforest_summary_json(
    forest: &IsolationForest,
    report: &AnomalyReport,
    graph: Option<&TransactionGraph>,
    top: usize,
    include_full_scores: bool,
) -> JsonValue {
    let flagged_count = report.flagged.iter().filter(|&&f| f).count();
    let mut stats = WelfordStats::new();
    for &s in &report.scores {
        let _ = stats.push(s);
    }

    let mut entries = vec![
        (
            "num_rows".to_string(),
            JsonValue::UInt(report.scores.len() as u64),
        ),
        (
            "num_trees".to_string(),
            JsonValue::UInt(forest.config().num_trees as u64),
        ),
        (
            "effective_subsample_size".to_string(),
            JsonValue::UInt(forest.effective_subsample_size() as u64),
        ),
        ("seed".to_string(), JsonValue::UInt(forest.config().seed)),
        ("c_psi".to_string(), JsonValue::Float(report.c_psi)),
        (
            "threshold_used".to_string(),
            JsonValue::Float(report.threshold_used),
        ),
        (
            "flagged_count".to_string(),
            JsonValue::UInt(flagged_count as u64),
        ),
        (
            "mean_score".to_string(),
            JsonValue::Float(stats.mean().unwrap_or(0.0)),
        ),
        (
            "std_score".to_string(),
            JsonValue::Float(stats.std_sample().unwrap_or(0.0)),
        ),
        (
            "min_score".to_string(),
            JsonValue::Float(stats.min().unwrap_or(0.0)),
        ),
        (
            "max_score".to_string(),
            JsonValue::Float(stats.max().unwrap_or(0.0)),
        ),
        (
            "top_anomalies".to_string(),
            JsonValue::Array(
                report
                    .top_k(top)
                    .into_iter()
                    .map(|(row_idx, score)| {
                        let mut row_entries = Vec::new();
                        if let Some(g) = graph {
                            row_entries.push((
                                "account".to_string(),
                                JsonValue::Str(
                                    g.account_id(row_idx).unwrap_or("unknown").to_string(),
                                ),
                            ));
                        }
                        row_entries.push(("row".to_string(), JsonValue::UInt(row_idx as u64)));
                        row_entries.push(("score".to_string(), JsonValue::Float(score)));
                        row_entries.push((
                            "mean_path_length".to_string(),
                            JsonValue::Float(report.mean_path_lengths[row_idx]),
                        ));
                        JsonValue::Object(row_entries)
                    })
                    .collect(),
            ),
        ),
    ];

    if include_full_scores {
        entries.push((
            "scores".to_string(),
            JsonValue::Array(
                report
                    .scores
                    .iter()
                    .copied()
                    .map(JsonValue::Float)
                    .collect(),
            ),
        ));
    }

    JsonValue::Object(entries)
}

fn cycle_report_json(report: &CycleReport) -> JsonValue {
    JsonValue::Object(vec![
        (
            "total_cycles".to_string(),
            JsonValue::UInt(report.total_cycles as u64),
        ),
        ("truncated".to_string(), JsonValue::Bool(report.truncated)),
        (
            "count_by_length".to_string(),
            JsonValue::Array(
                report
                    .count_by_length
                    .iter()
                    .map(|&(len, cnt)| {
                        JsonValue::Object(vec![
                            ("length".to_string(), JsonValue::UInt(len as u64)),
                            ("count".to_string(), JsonValue::UInt(cnt as u64)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

fn layering_report_json(report: &LayeringReport) -> JsonValue {
    JsonValue::Object(vec![
        (
            "total_chains".to_string(),
            JsonValue::UInt(report.total_chains as u64),
        ),
        ("truncated".to_string(), JsonValue::Bool(report.truncated)),
        (
            "count_by_hops".to_string(),
            JsonValue::Array(
                report
                    .count_by_hops
                    .iter()
                    .map(|&(hops, cnt)| {
                        JsonValue::Object(vec![
                            ("hops".to_string(), JsonValue::UInt(hops as u64)),
                            ("count".to_string(), JsonValue::UInt(cnt as u64)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut s = values.to_vec();
    s.sort_by(f64::total_cmp);
    let mid = s.len() / 2;
    if s.len().is_multiple_of(2) {
        0.5 * (s[mid - 1] + s[mid])
    } else {
        s[mid]
    }
}

fn summary_timing_json(samples: &[f64]) -> JsonValue {
    let med = median_f64(samples);
    let min_v = samples
        .iter()
        .copied()
        .min_by(f64::total_cmp)
        .unwrap_or(0.0);
    let max_v = samples
        .iter()
        .copied()
        .max_by(f64::total_cmp)
        .unwrap_or(0.0);
    let mean_v = if samples.is_empty() {
        0.0
    } else {
        samples.iter().sum::<f64>() / (samples.len() as f64)
    };
    JsonValue::Object(vec![
        ("median_ms".to_string(), JsonValue::Float(med)),
        ("min_ms".to_string(), JsonValue::Float(min_v)),
        ("max_ms".to_string(), JsonValue::Float(max_v)),
        ("mean_ms".to_string(), JsonValue::Float(mean_v)),
    ])
}

fn cmd_estimate(args: &[String]) -> Result<JsonValue> {
    let t_start = Instant::now();
    let input = require_opt(args, "--input")?;
    let threads = parse_usize_opt(args, "--threads", 0)?;
    let eff_threads = effective_threads(threads);
    let num_trees = parse_usize_opt(args, "--trees", 200)?;
    let top = parse_usize_opt(args, "--top", 10)?;

    let t_load = Instant::now();
    let dataset = load_auto_dataset(input, args, false)?;
    let load_ms = elapsed_ms(t_load);

    match dataset {
        LoadedDataset::Graph {
            mode,
            amounts,
            graph,
        } => {
            let explicit_seeds = match get_opt(args, "--seeds")? {
                Some(raw) => Some(parse_seeds(&graph, raw)?),
                None => None,
            };
            let cap_default = if graph.num_vertices() > 10_000 {
                Some(50_000)
            } else {
                None
            };
            let max_results = match get_opt(args, "--max-results")? {
                Some(raw) => Some(raw.parse::<usize>().map_err(|_| {
                    AmlgraphError::invalid_param("--max-results", format!("invalid usize `{raw}`"))
                })?),
                None => cap_default,
            };

            let mut pagerank_cfg = parse_pagerank_config(args)?;
            pagerank_cfg.num_threads = threads;
            let mut iforest_cfg = IForestConfig {
                num_trees,
                num_threads: threads,
                ..IForestConfig::default()
            };
            if let Some(seed_raw) = get_opt(args, "--seed")? {
                iforest_cfg.seed = seed_raw.parse::<u64>().map_err(|_| {
                    AmlgraphError::invalid_param("--seed", format!("invalid u64 `{seed_raw}`"))
                })?;
            }

            let params = GraphSuiteParams {
                threads,
                structuring_cfg: StructuringConfig::default(),
                topo_cycle_cfg: CycleConfig {
                    mode: CycleMode::TopologicalSimple,
                    max_length: parse_usize_opt(args, "--max-length", 4)?,
                    max_cycles: max_results,
                    ..CycleConfig::default()
                },
                temp_cycle_cfg: None,
                layering_cfg: LayeringConfig {
                    max_hops: parse_usize_opt(args, "--max-hops", 6)?,
                    max_chains: max_results,
                    ..LayeringConfig::default()
                },
                pagerank_cfg,
                iforest_cfg,
                standardize_features: has_flag(args, "--standardize"),
                explicit_seeds,
                canonical_seed_zero: false,
            };

            let out = run_graph_suite(&graph, &amounts, &params)?;
            let total_elapsed = elapsed_ms(t_start);

            Ok(JsonValue::Object(vec![
                (
                    "command".to_string(),
                    JsonValue::Str("estimate".to_string()),
                ),
                ("input".to_string(), JsonValue::Str(input.to_string())),
                ("dataset_mode".to_string(), JsonValue::Str(mode)),
                (
                    "threads_effective".to_string(),
                    JsonValue::UInt(eff_threads as u64),
                ),
                ("elapsed_ms".to_string(), JsonValue::Float(total_elapsed)),
                ("load_ms".to_string(), JsonValue::Float(load_ms)),
                ("timings_ms".to_string(), out.timings.to_json()),
                ("graph_summary".to_string(), graph_summary_json(&graph)?),
                (
                    "benford".to_string(),
                    benford_suite_json(&out.benford, false),
                ),
                (
                    "structuring".to_string(),
                    JsonValue::Object(vec![
                        (
                            "total_band_edges_scanned".to_string(),
                            JsonValue::UInt(out.structuring.total_band_edges_scanned as u64),
                        ),
                        (
                            "fan_in_count".to_string(),
                            JsonValue::UInt(out.structuring.fan_in_alerts.len() as u64),
                        ),
                        (
                            "fan_out_count".to_string(),
                            JsonValue::UInt(out.structuring.fan_out_alerts.len() as u64),
                        ),
                        (
                            "top_fan_in".to_string(),
                            alerts_to_json(&graph, &out.structuring.fan_in_alerts, top),
                        ),
                        (
                            "top_fan_out".to_string(),
                            alerts_to_json(&graph, &out.structuring.fan_out_alerts, top),
                        ),
                    ]),
                ),
                (
                    "motifs".to_string(),
                    JsonValue::Object(vec![
                        (
                            "topological_cycles".to_string(),
                            cycle_report_json(&out.topo_cycles),
                        ),
                        (
                            "layering_chains".to_string(),
                            layering_report_json(&out.layering),
                        ),
                    ]),
                ),
                (
                    "pagerank".to_string(),
                    pagerank_to_json(&graph, &out.pagerank, top, false),
                ),
                (
                    "ppr".to_string(),
                    JsonValue::Object(vec![
                        (
                            "seed_accounts".to_string(),
                            JsonValue::Array(
                                out.ppr_seeds
                                    .iter()
                                    .map(|s| {
                                        JsonValue::Object(vec![
                                            (
                                                "account".to_string(),
                                                JsonValue::Str(
                                                    graph
                                                        .account_id(s.vertex)
                                                        .unwrap_or("unknown")
                                                        .to_string(),
                                                ),
                                            ),
                                            (
                                                "vertex".to_string(),
                                                JsonValue::UInt(s.vertex as u64),
                                            ),
                                            ("weight".to_string(), JsonValue::Float(s.weight)),
                                        ])
                                    })
                                    .collect(),
                            ),
                        ),
                        (
                            "result".to_string(),
                            pagerank_to_json(&graph, &out.ppr, top, false),
                        ),
                    ]),
                ),
                (
                    "iforest".to_string(),
                    iforest_summary_json(
                        &out.iforest,
                        &out.anomaly_report,
                        Some(&graph),
                        top,
                        false,
                    ),
                ),
            ]))
        }
        LoadedDataset::Tabular {
            mode,
            benford_column,
            amounts,
            feature_matrix,
        } => {
            let t_b = Instant::now();
            let benford = BenfordAnalyzer::analyze_suite_with_threads(
                &amounts,
                &BenfordConfig::default(),
                threads,
            )?;
            let benford_ms = elapsed_ms(t_b);

            let (iforest_json, fit_ms, score_ms) = if let Some(ref fm) = feature_matrix {
                let if_cfg = IForestConfig {
                    num_trees,
                    num_threads: threads,
                    ..IForestConfig::default()
                };
                let t_fit = Instant::now();
                let forest = IsolationForest::fit(fm, if_cfg)?;
                let f_ms = elapsed_ms(t_fit);
                let t_sc = Instant::now();
                let rep = forest.score_matrix(fm)?;
                let s_ms = elapsed_ms(t_sc);
                (
                    iforest_summary_json(&forest, &rep, None, top, false),
                    f_ms,
                    s_ms,
                )
            } else {
                (JsonValue::Null, 0.0, 0.0)
            };

            let total_elapsed = elapsed_ms(t_start);
            Ok(JsonValue::Object(vec![
                (
                    "command".to_string(),
                    JsonValue::Str("estimate".to_string()),
                ),
                ("input".to_string(), JsonValue::Str(input.to_string())),
                ("dataset_mode".to_string(), JsonValue::Str(mode)),
                ("benford_column".to_string(), JsonValue::Str(benford_column)),
                (
                    "threads_effective".to_string(),
                    JsonValue::UInt(eff_threads as u64),
                ),
                ("elapsed_ms".to_string(), JsonValue::Float(total_elapsed)),
                ("load_ms".to_string(), JsonValue::Float(load_ms)),
                (
                    "timings_ms".to_string(),
                    JsonValue::Object(vec![
                        ("benford_ms".to_string(), JsonValue::Float(benford_ms)),
                        ("iforest_fit_ms".to_string(), JsonValue::Float(fit_ms)),
                        ("iforest_score_ms".to_string(), JsonValue::Float(score_ms)),
                    ]),
                ),
                ("benford".to_string(), benford_suite_json(&benford, false)),
                ("iforest".to_string(), iforest_json),
            ]))
        }
    }
}

fn cmd_parity(args: &[String]) -> Result<JsonValue> {
    let t_start = Instant::now();
    let input = require_opt(args, "--input")?;
    let threads = parse_usize_opt(args, "--threads", 0)?;
    let eff_threads = effective_threads(threads);
    let force_col = get_opt(args, "--column")?.is_some();

    let t_load = Instant::now();
    let dataset = load_auto_dataset(input, args, force_col)?;
    let load_ms = elapsed_ms(t_load);
    match dataset {
        LoadedDataset::Graph {
            mode,
            amounts,
            graph,
        } => {
            let explicit_seeds = match get_opt(args, "--seeds")? {
                Some(raw) => Some(parse_seeds(&graph, raw)?),
                None => None,
            };

            let mut pagerank_cfg = parse_pagerank_config(args)?;
            pagerank_cfg.num_threads = threads;

            let iforest_cfg = IForestConfig {
                num_trees: parse_usize_opt(args, "--trees", 200)?,
                subsample_size: parse_usize_opt(args, "--subsample", 256)?,
                seed: parse_u64_opt(args, "--seed", IForestConfig::default().seed)?,
                num_threads: threads,
                ..IForestConfig::default()
            };

            let max_len = parse_usize_opt(args, "--max-length", 4)?;
            let max_hops = parse_usize_opt(args, "--max-hops", 6)?;

            let params = GraphSuiteParams {
                threads,
                structuring_cfg: StructuringConfig::default(),
                topo_cycle_cfg: CycleConfig {
                    mode: CycleMode::TopologicalSimple,
                    min_length: 2,
                    max_length: max_len,
                    max_cycles: None,
                    ..CycleConfig::default()
                },
                temp_cycle_cfg: Some(CycleConfig {
                    mode: CycleMode::TemporalFlow,
                    min_length: 2,
                    max_length: max_len,
                    max_window_seconds: Some(86_400),
                    min_amount: 1_000.0,
                    max_cycles: None,
                    ..CycleConfig::default()
                }),
                layering_cfg: LayeringConfig {
                    min_hops: 3,
                    max_hops,
                    max_chains: None,
                    ..LayeringConfig::default()
                },
                pagerank_cfg,
                iforest_cfg,
                standardize_features: false,
                explicit_seeds,
                canonical_seed_zero: true,
            };

            let out = run_graph_suite(&graph, &amounts, &params)?;
            let include_full = graph.num_vertices() <= 10_000;
            let account_ids_json = if include_full {
                JsonValue::Array(
                    (0..graph.num_vertices())
                        .map(|v| {
                            JsonValue::Str(graph.account_id(v).unwrap_or("unknown").to_string())
                        })
                        .collect(),
                )
            } else {
                JsonValue::Null
            };

            Ok(JsonValue::Object(vec![
                ("command".to_string(), JsonValue::Str("parity".to_string())),
                ("input".to_string(), JsonValue::Str(input.to_string())),
                ("dataset_mode".to_string(), JsonValue::Str(mode)),
                (
                    "threads_effective".to_string(),
                    JsonValue::UInt(eff_threads as u64),
                ),
                (
                    "elapsed_ms".to_string(),
                    JsonValue::Float(elapsed_ms(t_start)),
                ),
                ("load_ms".to_string(), JsonValue::Float(load_ms)),
                ("timings_ms".to_string(), out.timings.to_json()),
                ("graph_summary".to_string(), graph_summary_json(&graph)?),
                ("account_ids".to_string(), account_ids_json),
                (
                    "benford".to_string(),
                    benford_suite_json(&out.benford, true),
                ),
                (
                    "structuring".to_string(),
                    JsonValue::Object(vec![
                        (
                            "total_band_edges_scanned".to_string(),
                            JsonValue::UInt(out.structuring.total_band_edges_scanned as u64),
                        ),
                        (
                            "fan_in_count".to_string(),
                            JsonValue::UInt(out.structuring.fan_in_alerts.len() as u64),
                        ),
                        (
                            "fan_out_count".to_string(),
                            JsonValue::UInt(out.structuring.fan_out_alerts.len() as u64),
                        ),
                        (
                            "fan_in_alerts".to_string(),
                            alerts_to_json(
                                &graph,
                                &out.structuring.fan_in_alerts,
                                out.structuring.fan_in_alerts.len(),
                            ),
                        ),
                        (
                            "fan_out_alerts".to_string(),
                            alerts_to_json(
                                &graph,
                                &out.structuring.fan_out_alerts,
                                out.structuring.fan_out_alerts.len(),
                            ),
                        ),
                    ]),
                ),
                (
                    "motifs".to_string(),
                    JsonValue::Object(vec![
                        (
                            "topological_cycles".to_string(),
                            cycle_report_json(&out.topo_cycles),
                        ),
                        (
                            "temporal_cycles".to_string(),
                            match out.temp_cycles {
                                Some(ref tc) => cycle_report_json(tc),
                                None => JsonValue::Null,
                            },
                        ),
                        (
                            "layering_chains".to_string(),
                            layering_report_json(&out.layering),
                        ),
                    ]),
                ),
                (
                    "pagerank".to_string(),
                    pagerank_to_json(&graph, &out.pagerank, 20, include_full),
                ),
                (
                    "ppr".to_string(),
                    JsonValue::Object(vec![
                        (
                            "seed_accounts".to_string(),
                            JsonValue::Array(
                                out.ppr_seeds
                                    .iter()
                                    .map(|s| {
                                        JsonValue::Object(vec![
                                            (
                                                "account".to_string(),
                                                JsonValue::Str(
                                                    graph
                                                        .account_id(s.vertex)
                                                        .unwrap_or("unknown")
                                                        .to_string(),
                                                ),
                                            ),
                                            (
                                                "vertex".to_string(),
                                                JsonValue::UInt(s.vertex as u64),
                                            ),
                                            ("weight".to_string(), JsonValue::Float(s.weight)),
                                        ])
                                    })
                                    .collect(),
                            ),
                        ),
                        (
                            "result".to_string(),
                            pagerank_to_json(&graph, &out.ppr, 20, include_full),
                        ),
                    ]),
                ),
                (
                    "iforest".to_string(),
                    iforest_summary_json(
                        &out.iforest,
                        &out.anomaly_report,
                        Some(&graph),
                        20,
                        include_full,
                    ),
                ),
            ]))
        }
        LoadedDataset::Tabular {
            mode,
            benford_column,
            amounts,
            feature_matrix,
        } => {
            let t_b = Instant::now();
            let benford = BenfordAnalyzer::analyze_suite_with_threads(
                &amounts,
                &BenfordConfig::default(),
                threads,
            )?;
            let benford_ms = elapsed_ms(t_b);
            let (iforest_json, fit_ms, score_ms) = if let Some(ref fm) = feature_matrix {
                let if_cfg = IForestConfig {
                    num_trees: parse_usize_opt(args, "--trees", 200)?,
                    subsample_size: parse_usize_opt(args, "--subsample", 256)?,
                    seed: parse_u64_opt(args, "--seed", IForestConfig::default().seed)?,
                    num_threads: threads,
                    ..IForestConfig::default()
                };
                let t_f = Instant::now();
                let forest = IsolationForest::fit(fm, if_cfg)?;
                let f_ms = elapsed_ms(t_f);
                let t_s = Instant::now();
                let rep = forest.score_matrix(fm)?;
                let s_ms = elapsed_ms(t_s);
                (
                    iforest_summary_json(&forest, &rep, None, 20, fm.num_rows() <= 10_000),
                    f_ms,
                    s_ms,
                )
            } else {
                (JsonValue::Null, 0.0, 0.0)
            };

            Ok(JsonValue::Object(vec![
                ("command".to_string(), JsonValue::Str("parity".to_string())),
                ("input".to_string(), JsonValue::Str(input.to_string())),
                ("dataset_mode".to_string(), JsonValue::Str(mode)),
                ("benford_column".to_string(), JsonValue::Str(benford_column)),
                (
                    "threads_effective".to_string(),
                    JsonValue::UInt(eff_threads as u64),
                ),
                (
                    "elapsed_ms".to_string(),
                    JsonValue::Float(elapsed_ms(t_start)),
                ),
                ("load_ms".to_string(), JsonValue::Float(load_ms)),
                (
                    "timings_ms".to_string(),
                    JsonValue::Object(vec![
                        ("benford_ms".to_string(), JsonValue::Float(benford_ms)),
                        ("iforest_fit_ms".to_string(), JsonValue::Float(fit_ms)),
                        ("iforest_score_ms".to_string(), JsonValue::Float(score_ms)),
                        (
                            "total_compute_ms".to_string(),
                            JsonValue::Float(benford_ms + fit_ms + score_ms),
                        ),
                    ]),
                ),
                ("benford".to_string(), benford_suite_json(&benford, true)),
                ("iforest".to_string(), iforest_json),
            ]))
        }
    }
}

fn cmd_bench(args: &[String]) -> Result<JsonValue> {
    let input = get_opt(args, "--input")?.unwrap_or("synthetic");
    let runs = parse_usize_opt(args, "--runs", 3)?;
    if runs == 0 {
        return Err(AmlgraphError::invalid_param("--runs", "must be >= 1"));
    }
    let warmup = parse_usize_opt(args, "--warmup", 0)?;
    let threads = parse_usize_opt(args, "--threads", 0)?;
    let eff_threads = effective_threads(threads);
    let num_trees = parse_usize_opt(args, "--trees", 200)?;

    let t_cold_total = Instant::now();
    let t_load = Instant::now();
    let (dataset, synthetic_seeds) = if matches!(input, "synthetic" | "scale") {
        let v = parse_usize_opt(args, "--vertices", 100_000)?;
        let e = parse_usize_opt(args, "--edges", 1_000_000)?;
        let seed = parse_u64_opt(args, "--seed", 2026_1228)?;
        let (graph, seeds) = generate_synthetic_aml_graph(v, e, seed)?;
        let amounts = graph.all_amounts().to_vec();
        (
            LoadedDataset::Graph {
                mode: format!("synthetic_scale_V{v}_E{e}"),
                amounts,
                graph: Box::new(graph),
            },
            Some(seeds),
        )
    } else {
        (load_auto_dataset(input, args, false)?, None)
    };
    let cold_load_ms = elapsed_ms(t_load);

    match dataset {
        LoadedDataset::Graph {
            mode,
            amounts,
            graph,
        } => {
            let explicit_seeds = match get_opt(args, "--seeds")? {
                Some(raw) => Some(parse_seeds(&graph, raw)?),
                None => synthetic_seeds,
            };
            let cap_default = if graph.num_vertices() > 10_000 {
                Some(50_000)
            } else {
                None
            };
            let max_results = match get_opt(args, "--max-results")? {
                Some(raw) => Some(raw.parse::<usize>().map_err(|_| {
                    AmlgraphError::invalid_param("--max-results", format!("invalid usize `{raw}`"))
                })?),
                None => cap_default,
            };

            let max_len = parse_usize_opt(args, "--max-length", 4)?;
            let temp_cycle_cfg = if has_flag(args, "--temporal-cycles") {
                Some(CycleConfig {
                    mode: CycleMode::TemporalFlow,
                    min_length: 2,
                    max_length: max_len,
                    max_window_seconds: Some(86_400),
                    min_amount: 1_000.0,
                    max_cycles: max_results,
                    ..CycleConfig::default()
                })
            } else {
                None
            };

            let mut pagerank_cfg = parse_pagerank_config(args)?;
            pagerank_cfg.num_threads = threads;

            let params = GraphSuiteParams {
                threads,
                structuring_cfg: StructuringConfig::default(),
                topo_cycle_cfg: CycleConfig {
                    mode: CycleMode::TopologicalSimple,
                    max_length: max_len,
                    max_cycles: max_results,
                    ..CycleConfig::default()
                },
                temp_cycle_cfg,
                layering_cfg: LayeringConfig {
                    max_hops: parse_usize_opt(args, "--max-hops", 6)?,
                    max_chains: max_results,
                    ..LayeringConfig::default()
                },
                pagerank_cfg,
                iforest_cfg: IForestConfig {
                    num_trees,
                    num_threads: threads,
                    ..IForestConfig::default()
                },
                standardize_features: false,
                explicit_seeds,
                canonical_seed_zero: has_flag(args, "--canonical-seed-zero"),
            };

            // Cold execution (end-to-end including initial load + first compute pass).
            // When warmup == 0, run 0 IS included in the `runs` timed passes (matching Python/R/Stata
            // exact run count); when warmup > 0, `warmup` warmup passes precede `runs` timed passes.
            let cold_out = run_graph_suite(&graph, &amounts, &params)?;
            let cold_compute_ms = cold_out.timings.total_compute_ms;
            let cold_total_ms = elapsed_ms(t_cold_total);

            let mut total_samples = Vec::with_capacity(runs);
            let mut benford_samples = Vec::with_capacity(runs);
            let mut structuring_samples = Vec::with_capacity(runs);
            let mut motifs_samples = Vec::with_capacity(runs);
            let mut pagerank_samples = Vec::with_capacity(runs);
            let mut ppr_samples = Vec::with_capacity(runs);
            let mut features_samples = Vec::with_capacity(runs);
            let mut if_fit_samples = Vec::with_capacity(runs);
            let mut if_score_samples = Vec::with_capacity(runs);

            let extra_runs = if warmup == 0 {
                total_samples.push(cold_out.timings.total_compute_ms);
                benford_samples.push(cold_out.timings.benford_ms);
                structuring_samples.push(cold_out.timings.structuring_ms);
                motifs_samples.push(cold_out.timings.motifs_ms);
                pagerank_samples.push(cold_out.timings.pagerank_ms);
                ppr_samples.push(cold_out.timings.ppr_ms);
                features_samples.push(cold_out.timings.features_ms);
                if_fit_samples.push(cold_out.timings.iforest_fit_ms);
                if_score_samples.push(cold_out.timings.iforest_score_ms);
                runs.saturating_sub(1)
            } else {
                for _ in 1..warmup {
                    let _ = run_graph_suite(&graph, &amounts, &params)?;
                }
                runs
            };

            let mut last_out = cold_out;
            for _ in 0..extra_runs {
                let res = run_graph_suite(&graph, &amounts, &params)?;
                total_samples.push(res.timings.total_compute_ms);
                benford_samples.push(res.timings.benford_ms);
                structuring_samples.push(res.timings.structuring_ms);
                motifs_samples.push(res.timings.motifs_ms);
                pagerank_samples.push(res.timings.pagerank_ms);
                ppr_samples.push(res.timings.ppr_ms);
                features_samples.push(res.timings.features_ms);
                if_fit_samples.push(res.timings.iforest_fit_ms);
                if_score_samples.push(res.timings.iforest_score_ms);
                last_out = res;
            }

            let median_compute_ms = median_f64(&total_samples);
            let edges_per_sec = if median_compute_ms > 0.0 {
                (graph.num_edges() as f64) / (median_compute_ms / 1_000.0)
            } else {
                0.0
            };

            let threads_1_ms = if eff_threads <= 1 {
                median_compute_ms
            } else {
                let mut single_pr = params.pagerank_cfg;
                single_pr.num_threads = 1;
                let mut single_if = params.iforest_cfg;
                single_if.num_threads = 1;
                let single_params = GraphSuiteParams {
                    threads: 1,
                    structuring_cfg: params.structuring_cfg,
                    topo_cycle_cfg: params.topo_cycle_cfg,
                    temp_cycle_cfg: params.temp_cycle_cfg,
                    layering_cfg: params.layering_cfg,
                    pagerank_cfg: single_pr,
                    iforest_cfg: single_if,
                    standardize_features: params.standardize_features,
                    explicit_seeds: params.explicit_seeds.clone(),
                    canonical_seed_zero: params.canonical_seed_zero,
                };
                run_graph_suite(&graph, &amounts, &single_params)?
                    .timings
                    .total_compute_ms
            };
            let scaling_speedup = if median_compute_ms > 0.0 {
                threads_1_ms / median_compute_ms
            } else {
                0.0
            };

            Ok(JsonValue::Object(vec![
                ("command".to_string(), JsonValue::Str("bench".to_string())),
                ("input".to_string(), JsonValue::Str(input.to_string())),
                ("dataset_mode".to_string(), JsonValue::Str(mode)),
                ("runs".to_string(), JsonValue::UInt(runs as u64)),
                ("warmup".to_string(), JsonValue::UInt(warmup as u64)),
                (
                    "threads_effective".to_string(),
                    JsonValue::UInt(eff_threads as u64),
                ),
                ("cold_total_ms".to_string(), JsonValue::Float(cold_total_ms)),
                ("cold_load_ms".to_string(), JsonValue::Float(cold_load_ms)),
                (
                    "cold_compute_ms".to_string(),
                    JsonValue::Float(cold_compute_ms),
                ),
                ("median_ms".to_string(), JsonValue::Float(median_compute_ms)),
                (
                    "scale_ms_median".to_string(),
                    JsonValue::Float(median_compute_ms),
                ),
                (
                    "threads_scaling".to_string(),
                    JsonValue::Object(vec![
                        ("threads_1_ms".to_string(), JsonValue::Float(threads_1_ms)),
                        ("threads_n".to_string(), JsonValue::UInt(eff_threads as u64)),
                        (
                            "threads_n_ms".to_string(),
                            JsonValue::Float(median_compute_ms),
                        ),
                        ("speedup_x".to_string(), JsonValue::Float(scaling_speedup)),
                    ]),
                ),
                (
                    "warm_compute_runs_ms".to_string(),
                    JsonValue::Array(
                        total_samples
                            .iter()
                            .copied()
                            .map(JsonValue::Float)
                            .collect(),
                    ),
                ),
                ("edges_per_sec".to_string(), JsonValue::Float(edges_per_sec)),
                (
                    "stage_timings".to_string(),
                    JsonValue::Object(vec![
                        (
                            "total_compute".to_string(),
                            summary_timing_json(&total_samples),
                        ),
                        ("benford".to_string(), summary_timing_json(&benford_samples)),
                        (
                            "structuring".to_string(),
                            summary_timing_json(&structuring_samples),
                        ),
                        ("motifs".to_string(), summary_timing_json(&motifs_samples)),
                        (
                            "pagerank".to_string(),
                            summary_timing_json(&pagerank_samples),
                        ),
                        ("ppr".to_string(), summary_timing_json(&ppr_samples)),
                        (
                            "features".to_string(),
                            summary_timing_json(&features_samples),
                        ),
                        (
                            "iforest_fit".to_string(),
                            summary_timing_json(&if_fit_samples),
                        ),
                        (
                            "iforest_score".to_string(),
                            summary_timing_json(&if_score_samples),
                        ),
                    ]),
                ),
                (
                    "key_estimates".to_string(),
                    JsonValue::Object(vec![
                        ("graph_summary".to_string(), graph_summary_json(&graph)?),
                        (
                            "benford_d1_chi2".to_string(),
                            JsonValue::Float(last_out.benford.first_digit.chi2_stat),
                        ),
                        (
                            "benford_d1_mad".to_string(),
                            JsonValue::Float(last_out.benford.first_digit.mad),
                        ),
                        (
                            "benford_d12_mad".to_string(),
                            JsonValue::Float(last_out.benford.first_two_digits.mad),
                        ),
                        (
                            "structuring_fan_in_alerts".to_string(),
                            JsonValue::UInt(last_out.structuring.fan_in_alerts.len() as u64),
                        ),
                        (
                            "structuring_fan_out_alerts".to_string(),
                            JsonValue::UInt(last_out.structuring.fan_out_alerts.len() as u64),
                        ),
                        (
                            "cycles_detected".to_string(),
                            JsonValue::UInt(last_out.topo_cycles.total_cycles as u64),
                        ),
                        (
                            "cycles_truncated".to_string(),
                            JsonValue::Bool(last_out.topo_cycles.truncated),
                        ),
                        (
                            "layering_chains_detected".to_string(),
                            JsonValue::UInt(last_out.layering.total_chains as u64),
                        ),
                        (
                            "pagerank_iterations".to_string(),
                            JsonValue::UInt(last_out.pagerank.iterations as u64),
                        ),
                        (
                            "pagerank_residual_l1".to_string(),
                            JsonValue::Float(last_out.pagerank.residual_l1),
                        ),
                        (
                            "ppr_iterations".to_string(),
                            JsonValue::UInt(last_out.ppr.iterations as u64),
                        ),
                        (
                            "iforest_flagged_count".to_string(),
                            JsonValue::UInt(
                                last_out
                                    .anomaly_report
                                    .flagged
                                    .iter()
                                    .filter(|&&f| f)
                                    .count() as u64,
                            ),
                        ),
                    ]),
                ),
            ]))
        }
        LoadedDataset::Tabular {
            mode,
            benford_column,
            amounts,
            feature_matrix,
        } => {
            struct TabularBenchPass {
                benford: BenfordSuiteReport,
                iforest: Option<(IsolationForest, AnomalyReport)>,
                benford_ms: f64,
                fit_ms: f64,
                score_ms: f64,
            }
            let run_once = || -> Result<TabularBenchPass> {
                let t0 = Instant::now();
                let ben = BenfordAnalyzer::analyze_suite_with_threads(
                    &amounts,
                    &BenfordConfig::default(),
                    threads,
                )?;
                let b_ms = elapsed_ms(t0);
                let (if_out, f_ms, s_ms) = if let Some(ref fm) = feature_matrix {
                    let tf = Instant::now();
                    let forest = IsolationForest::fit(
                        fm,
                        IForestConfig {
                            num_trees,
                            num_threads: threads,
                            ..IForestConfig::default()
                        },
                    )?;
                    let fit_elapsed = elapsed_ms(tf);
                    let ts = Instant::now();
                    let rep = forest.score_matrix(fm)?;
                    let score_elapsed = elapsed_ms(ts);
                    (Some((forest, rep)), fit_elapsed, score_elapsed)
                } else {
                    (None, 0.0, 0.0)
                };
                Ok(TabularBenchPass {
                    benford: ben,
                    iforest: if_out,
                    benford_ms: b_ms,
                    fit_ms: f_ms,
                    score_ms: s_ms,
                })
            };

            let cold = run_once()?;
            let cold_compute_ms = cold.benford_ms + cold.fit_ms + cold.score_ms;
            let cold_total_ms = elapsed_ms(t_cold_total);

            let mut total_samples = Vec::with_capacity(runs);
            let mut ben_samples = Vec::with_capacity(runs);
            let mut fit_samples = Vec::with_capacity(runs);
            let mut score_samples = Vec::with_capacity(runs);

            let extra_runs = if warmup == 0 {
                ben_samples.push(cold.benford_ms);
                fit_samples.push(cold.fit_ms);
                score_samples.push(cold.score_ms);
                total_samples.push(cold_compute_ms);
                runs.saturating_sub(1)
            } else {
                for _ in 1..warmup {
                    let _ = run_once()?;
                }
                runs
            };

            let mut last_ben = cold.benford;
            let mut last_if = cold.iforest;

            for _ in 0..extra_runs {
                let pass = run_once()?;
                ben_samples.push(pass.benford_ms);
                fit_samples.push(pass.fit_ms);
                score_samples.push(pass.score_ms);
                total_samples.push(pass.benford_ms + pass.fit_ms + pass.score_ms);
                last_ben = pass.benford;
                last_if = pass.iforest;
            }

            let med_ms = median_f64(&total_samples);
            let threads_1_ms = if eff_threads <= 1 {
                med_ms
            } else {
                let t0 = Instant::now();
                let _ = BenfordAnalyzer::analyze_suite_with_threads(
                    &amounts,
                    &BenfordConfig::default(),
                    1,
                )?;
                let mut total_1t = elapsed_ms(t0);
                if let Some(ref fm) = feature_matrix {
                    let tf = Instant::now();
                    let forest = IsolationForest::fit(
                        fm,
                        IForestConfig {
                            num_trees,
                            num_threads: 1,
                            ..IForestConfig::default()
                        },
                    )?;
                    total_1t += elapsed_ms(tf);
                    let ts = Instant::now();
                    let _ = forest.score_matrix(fm)?;
                    total_1t += elapsed_ms(ts);
                }
                total_1t
            };
            let scaling_speedup = if med_ms > 0.0 {
                threads_1_ms / med_ms
            } else {
                0.0
            };

            Ok(JsonValue::Object(vec![
                ("command".to_string(), JsonValue::Str("bench".to_string())),
                ("input".to_string(), JsonValue::Str(input.to_string())),
                ("dataset_mode".to_string(), JsonValue::Str(mode)),
                ("benford_column".to_string(), JsonValue::Str(benford_column)),
                ("runs".to_string(), JsonValue::UInt(runs as u64)),
                (
                    "threads_effective".to_string(),
                    JsonValue::UInt(eff_threads as u64),
                ),
                ("cold_total_ms".to_string(), JsonValue::Float(cold_total_ms)),
                ("cold_load_ms".to_string(), JsonValue::Float(cold_load_ms)),
                (
                    "cold_compute_ms".to_string(),
                    JsonValue::Float(cold_compute_ms),
                ),
                ("median_ms".to_string(), JsonValue::Float(med_ms)),
                ("scale_ms_median".to_string(), JsonValue::Float(med_ms)),
                (
                    "threads_scaling".to_string(),
                    JsonValue::Object(vec![
                        ("threads_1_ms".to_string(), JsonValue::Float(threads_1_ms)),
                        ("threads_n".to_string(), JsonValue::UInt(eff_threads as u64)),
                        ("threads_n_ms".to_string(), JsonValue::Float(med_ms)),
                        ("speedup_x".to_string(), JsonValue::Float(scaling_speedup)),
                    ]),
                ),
                (
                    "warm_compute_runs_ms".to_string(),
                    JsonValue::Array(
                        total_samples
                            .iter()
                            .copied()
                            .map(JsonValue::Float)
                            .collect(),
                    ),
                ),
                (
                    "stage_timings".to_string(),
                    JsonValue::Object(vec![
                        ("benford".to_string(), summary_timing_json(&ben_samples)),
                        ("iforest_fit".to_string(), summary_timing_json(&fit_samples)),
                        (
                            "iforest_score".to_string(),
                            summary_timing_json(&score_samples),
                        ),
                    ]),
                ),
                (
                    "key_estimates".to_string(),
                    JsonValue::Object(vec![
                        (
                            "used_count".to_string(),
                            JsonValue::UInt(last_ben.used_count as u64),
                        ),
                        (
                            "benford_d1_chi2".to_string(),
                            JsonValue::Float(last_ben.first_digit.chi2_stat),
                        ),
                        (
                            "benford_d1_mad".to_string(),
                            JsonValue::Float(last_ben.first_digit.mad),
                        ),
                        (
                            "benford_d1_conformity".to_string(),
                            JsonValue::Str(last_ben.first_digit.conformity.to_string()),
                        ),
                        (
                            "benford_d12_mad".to_string(),
                            JsonValue::Float(last_ben.first_two_digits.mad),
                        ),
                        (
                            "iforest_flagged_count".to_string(),
                            match last_if {
                                Some((_, ref rep)) => JsonValue::UInt(
                                    rep.flagged.iter().filter(|&&f| f).count() as u64,
                                ),
                                None => JsonValue::Null,
                            },
                        ),
                    ]),
                ),
            ]))
        }
    }
}

fn cmd_demo(args: &[String]) -> Result<()> {
    let t_total = Instant::now();
    let threads = parse_usize_opt(args, "--threads", 0)?;
    let eff_threads = effective_threads(threads);
    let num_trees = parse_usize_opt(args, "--trees", 200)?;

    let t_gen = Instant::now();
    let (graph, seeds) = generate_synthetic_aml_graph(2_000, 10_000, 2026_0101)?;
    let gen_ms = elapsed_ms(t_gen);
    let amounts = graph.all_amounts().to_vec();

    let params = GraphSuiteParams {
        threads,
        structuring_cfg: StructuringConfig::default(),
        topo_cycle_cfg: CycleConfig {
            mode: CycleMode::TopologicalSimple,
            min_length: 2,
            max_length: 4,
            max_cycles: None,
            ..CycleConfig::default()
        },
        temp_cycle_cfg: Some(CycleConfig {
            mode: CycleMode::TemporalFlow,
            min_length: 2,
            max_length: 4,
            max_window_seconds: Some(86_400),
            min_amount: 10_000.0,
            max_cycles: None,
            ..CycleConfig::default()
        }),
        layering_cfg: LayeringConfig {
            min_hops: 3,
            max_hops: 6,
            min_initial_amount: 20_000.0,
            max_chains: None,
            ..LayeringConfig::default()
        },
        pagerank_cfg: PageRankConfig {
            num_threads: threads,
            ..PageRankConfig::default()
        },
        iforest_cfg: IForestConfig {
            num_trees,
            num_threads: threads,
            contamination: Some(0.01),
            ..IForestConfig::default()
        },
        standardize_features: true,
        explicit_seeds: Some(seeds),
        canonical_seed_zero: false,
    };

    let out = run_graph_suite(&graph, &amounts, &params)?;
    let total_ms = elapsed_ms(t_total);
    let summary = graph.summary()?;
    let flagged_count = out.anomaly_report.flagged.iter().filter(|&&f| f).count();

    println!("========================================================================");
    println!("  amlgraph-rs — Bank Payment Graph Analytics & Forensics Demo");
    println!("  Pure Base Rust (0 external crates) | Threads: {eff_threads}");
    println!("========================================================================");
    println!(
        "Graph:        V = {:>6} accounts | E = {:>7} transfers | Vol = ${:.2}",
        summary.num_vertices, summary.num_edges, summary.total_volume
    );
    println!(
        "Benford D1:   chi2 = {:>8.3} (p = {:.3e}) | MAD = {:.5} [{}]",
        out.benford.first_digit.chi2_stat,
        out.benford.first_digit.chi2_pvalue,
        out.benford.first_digit.mad,
        out.benford.first_digit.conformity
    );
    println!(
        "Benford D2:   chi2 = {:>8.3} (p = {:.3e}) | MAD = {:.5} [{}]",
        out.benford.second_digit.chi2_stat,
        out.benford.second_digit.chi2_pvalue,
        out.benford.second_digit.mad,
        out.benford.second_digit.conformity
    );
    println!(
        "Benford D12:  chi2 = {:>8.3} (p = {:.3e}) | MAD = {:.5} [{}]",
        out.benford.first_two_digits.chi2_stat,
        out.benford.first_two_digits.chi2_pvalue,
        out.benford.first_two_digits.mad,
        out.benford.first_two_digits.conformity
    );
    println!(
        "Mantissa Arc: L2 = {:.6} (Rayleigh p = {:.3e}) | OOM = {:.2}",
        out.benford.mantissa_arc.l2_stat,
        out.benford.mantissa_arc.rayleigh_pvalue,
        out.benford.mantissa_arc.order_of_magnitude
    );
    println!(
        "Structuring:  Fan-In alerts = {} | Fan-Out alerts = {} | Band edges = {}",
        out.structuring.fan_in_alerts.len(),
        out.structuring.fan_out_alerts.len(),
        out.structuring.total_band_edges_scanned
    );
    if let Some(fi) = out.structuring.fan_in_alerts.first() {
        println!(
            "  Top Fan-In:  {} (tx={}, cps={}, total=${:.2}, intensity={:.3})",
            graph.account_id(fi.vertex).unwrap_or("unknown"),
            fi.tx_count,
            fi.distinct_counterparties,
            fi.total_amount,
            fi.intensity_score
        );
    }
    if let Some(fo) = out.structuring.fan_out_alerts.first() {
        println!(
            "  Top Fan-Out: {} (tx={}, cps={}, total=${:.2}, intensity={:.3})",
            graph.account_id(fo.vertex).unwrap_or("unknown"),
            fo.tx_count,
            fo.distinct_counterparties,
            fo.total_amount,
            fo.intensity_score
        );
    }
    println!(
        "Motifs:       Topological cycles (L<=4) = {} | Temporal cycles = {} | Layering chains = {}",
        out.topo_cycles.total_cycles,
        out.temp_cycles.as_ref().map_or(0, |c| c.total_cycles),
        out.layering.total_chains
    );
    println!(
        "PageRank:     iters = {} | converged = {} | L1 residual = {:.3e}",
        out.pagerank.iterations, out.pagerank.converged, out.pagerank.residual_l1
    );
    println!(
        "PPR Risk:     iters = {} | seeds = [acct_0, acct_1] | L1 residual = {:.3e}",
        out.ppr.iterations, out.ppr.residual_l1
    );
    println!(
        "iForest:      trees = {} | psi = {} | threshold = {:.4} | flagged = {}",
        num_trees,
        out.iforest.effective_subsample_size(),
        out.anomaly_report.threshold_used,
        flagged_count
    );
    println!("  Top 5 Anomalous Accounts:");
    for (rank, (v, score)) in out.anomaly_report.top_k(5).into_iter().enumerate() {
        println!(
            "    #{:<2} {:<10} score = {:.5} | E[h] = {:.3} | PR = {:.3e} | PPR = {:.3e}",
            rank + 1,
            graph.account_id(v).unwrap_or("unknown"),
            score,
            out.anomaly_report.mean_path_lengths[v],
            out.pagerank.scores[v],
            out.ppr.scores[v]
        );
    }
    println!("------------------------------------------------------------------------");
    println!(
        "Timings (ms): gen={:.2} | benford={:.2} | struct={:.2} | motifs={:.2} | pr={:.2} | ppr={:.2} | feat={:.2} | if_fit={:.2} | if_score={:.2} | total={:.2}",
        gen_ms,
        out.timings.benford_ms,
        out.timings.structuring_ms,
        out.timings.motifs_ms,
        out.timings.pagerank_ms,
        out.timings.ppr_ms,
        out.timings.features_ms,
        out.timings.iforest_fit_ms,
        out.timings.iforest_score_ms,
        total_ms
    );
    println!("========================================================================");

    if let Some(out_path) = get_opt(args, "--output")? {
        let json = JsonValue::Object(vec![
            ("command".to_string(), JsonValue::Str("demo".to_string())),
            (
                "threads_effective".to_string(),
                JsonValue::UInt(eff_threads as u64),
            ),
            ("elapsed_ms".to_string(), JsonValue::Float(total_ms)),
            ("timings_ms".to_string(), out.timings.to_json()),
            ("graph_summary".to_string(), graph_summary_json(&graph)?),
            (
                "benford".to_string(),
                benford_suite_json(&out.benford, false),
            ),
            (
                "structuring_fan_in_count".to_string(),
                JsonValue::UInt(out.structuring.fan_in_alerts.len() as u64),
            ),
            (
                "structuring_fan_out_count".to_string(),
                JsonValue::UInt(out.structuring.fan_out_alerts.len() as u64),
            ),
            (
                "topological_cycles".to_string(),
                cycle_report_json(&out.topo_cycles),
            ),
            (
                "layering_chains".to_string(),
                layering_report_json(&out.layering),
            ),
            (
                "iforest".to_string(),
                iforest_summary_json(&out.iforest, &out.anomaly_report, Some(&graph), 10, false),
            ),
        ]);
        write_json_file(out_path, &json, 2)?;
    }

    Ok(())
}

fn cmd_benford(args: &[String]) -> Result<JsonValue> {
    let input = require_opt(args, "--input")?;
    let column = require_opt(args, "--column")?;
    let threads = parse_usize_opt(args, "--threads", 0)?;
    let min_value = match get_opt(args, "--min-value")? {
        Some(raw) => Some(raw.parse::<f64>().map_err(|_| {
            AmlgraphError::invalid_param("--min-value", format!("invalid f64 `{raw}`"))
        })?),
        None => None,
    };
    let config = BenfordConfig {
        use_absolute_value: has_flag(args, "--abs"),
        min_value,
    };
    let values = read_numeric_column(input, column, false)?;
    let report = BenfordAnalyzer::analyze_suite_with_threads(&values, &config, threads)?;

    Ok(JsonValue::Object(vec![
        ("input".to_string(), JsonValue::Str(input.to_string())),
        ("column".to_string(), JsonValue::Str(column.to_string())),
        (
            "total_input".to_string(),
            JsonValue::UInt(report.total_input as u64),
        ),
        (
            "used_count".to_string(),
            JsonValue::UInt(report.used_count as u64),
        ),
        (
            "excluded_non_finite".to_string(),
            JsonValue::UInt(report.excluded_non_finite as u64),
        ),
        (
            "excluded_non_positive".to_string(),
            JsonValue::UInt(report.excluded_non_positive as u64),
        ),
        (
            "excluded_below_min".to_string(),
            JsonValue::UInt(report.excluded_below_min as u64),
        ),
        (
            "first_digit".to_string(),
            benford_result_json(&report.first_digit, false),
        ),
        (
            "second_digit".to_string(),
            benford_result_json(&report.second_digit, false),
        ),
        (
            "first_two_digits".to_string(),
            benford_result_json(&report.first_two_digits, false),
        ),
        (
            "mantissa_arc".to_string(),
            JsonValue::Object(vec![
                (
                    "l2_stat".to_string(),
                    JsonValue::Float(report.mantissa_arc.l2_stat),
                ),
                (
                    "rayleigh_pvalue".to_string(),
                    JsonValue::Float(report.mantissa_arc.rayleigh_pvalue),
                ),
                (
                    "mean_mantissa".to_string(),
                    JsonValue::Float(report.mantissa_arc.mean_mantissa),
                ),
                (
                    "variance_mantissa".to_string(),
                    JsonValue::Float(report.mantissa_arc.variance_mantissa),
                ),
                (
                    "order_of_magnitude".to_string(),
                    JsonValue::Float(report.mantissa_arc.order_of_magnitude),
                ),
            ]),
        ),
    ]))
}

fn cmd_structuring(args: &[String]) -> Result<JsonValue> {
    let graph = load_graph(args)?;
    let mut cfg = StructuringConfig::default();
    cfg.min_amount = parse_f64_opt(args, "--min-amount", cfg.min_amount)?;
    cfg.max_amount = parse_f64_opt(args, "--max-amount", cfg.max_amount)?;
    cfg.window_seconds = parse_i64_opt(args, "--window", cfg.window_seconds)?;
    cfg.min_tx_count = parse_usize_opt(args, "--min-tx", cfg.min_tx_count)?;
    cfg.min_distinct_counterparties =
        parse_usize_opt(args, "--min-cp", cfg.min_distinct_counterparties)?;
    let top = parse_usize_opt(args, "--top", 10)?;
    let threads = parse_usize_opt(args, "--threads", 0)?;

    let report = StructuringDetector::detect_with_threads(&graph, &cfg, threads)?;

    Ok(JsonValue::Object(vec![
        (
            "num_vertices".to_string(),
            JsonValue::UInt(graph.num_vertices() as u64),
        ),
        (
            "num_edges".to_string(),
            JsonValue::UInt(graph.num_edges() as u64),
        ),
        (
            "total_band_edges_scanned".to_string(),
            JsonValue::UInt(report.total_band_edges_scanned as u64),
        ),
        (
            "fan_in_count".to_string(),
            JsonValue::UInt(report.fan_in_alerts.len() as u64),
        ),
        (
            "fan_out_count".to_string(),
            JsonValue::UInt(report.fan_out_alerts.len() as u64),
        ),
        (
            "top_fan_in".to_string(),
            alerts_to_json(&graph, &report.fan_in_alerts, top),
        ),
        (
            "top_fan_out".to_string(),
            alerts_to_json(&graph, &report.fan_out_alerts, top),
        ),
    ]))
}

fn cmd_motifs(args: &[String]) -> Result<JsonValue> {
    let graph = load_graph(args)?;
    let threads = parse_usize_opt(args, "--threads", 0)?;
    let mut c_cfg = CycleConfig::default();
    if let Some(mode_str) = get_opt(args, "--mode")? {
        c_cfg.mode = match mode_str {
            "topological" => CycleMode::TopologicalSimple,
            "temporal" => CycleMode::TemporalFlow,
            other => {
                return Err(AmlgraphError::invalid_param(
                    "--mode",
                    format!("expected `topological` or `temporal`, got `{other}`"),
                ));
            }
        };
    }
    c_cfg.max_length = parse_usize_opt(args, "--max-length", c_cfg.max_length)?;
    let mut l_cfg = LayeringConfig::default();
    l_cfg.max_hops = parse_usize_opt(args, "--max-hops", l_cfg.max_hops)?;
    if let Some(cap_raw) = get_opt(args, "--max-results")? {
        let cap = cap_raw.parse::<usize>().map_err(|_| {
            AmlgraphError::invalid_param("--max-results", format!("invalid usize `{cap_raw}`"))
        })?;
        c_cfg.max_cycles = Some(cap);
        l_cfg.max_chains = Some(cap);
    }

    let cycles = MotifDetector::detect_cycles_with_threads(&graph, &c_cfg, threads)?;
    let layering = MotifDetector::detect_layering_chains_with_threads(&graph, &l_cfg, threads)?;

    Ok(JsonValue::Object(vec![
        (
            "total_cycles".to_string(),
            JsonValue::UInt(cycles.total_cycles as u64),
        ),
        (
            "cycles_truncated".to_string(),
            JsonValue::Bool(cycles.truncated),
        ),
        (
            "cycles_by_length".to_string(),
            JsonValue::Array(
                cycles
                    .count_by_length
                    .into_iter()
                    .map(|(len, cnt)| {
                        JsonValue::Object(vec![
                            ("length".to_string(), JsonValue::UInt(len as u64)),
                            ("count".to_string(), JsonValue::UInt(cnt as u64)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "total_layering_chains".to_string(),
            JsonValue::UInt(layering.total_chains as u64),
        ),
        (
            "layering_truncated".to_string(),
            JsonValue::Bool(layering.truncated),
        ),
        (
            "layering_by_hops".to_string(),
            JsonValue::Array(
                layering
                    .count_by_hops
                    .into_iter()
                    .map(|(hops, cnt)| {
                        JsonValue::Object(vec![
                            ("hops".to_string(), JsonValue::UInt(hops as u64)),
                            ("count".to_string(), JsonValue::UInt(cnt as u64)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ]))
}

fn parse_pagerank_config(args: &[String]) -> Result<PageRankConfig> {
    let mut cfg = PageRankConfig::default();
    cfg.damping = parse_f64_opt(args, "--damping", cfg.damping)?;
    cfg.tolerance = parse_f64_opt(args, "--tol", cfg.tolerance)?;
    cfg.num_threads = parse_usize_opt(args, "--threads", cfg.num_threads)?;
    if let Some(w_str) = get_opt(args, "--weights")? {
        cfg.weight_mode = match w_str {
            "amount" => EdgeWeightMode::AmountWeighted,
            "multi" => EdgeWeightMode::UnweightedMultigraph,
            "simple" => EdgeWeightMode::UnweightedSimple,
            other => {
                return Err(AmlgraphError::invalid_param(
                    "--weights",
                    format!("expected `amount`, `multi`, or `simple`, got `{other}`"),
                ));
            }
        };
    }
    if let Some(d_str) = get_opt(args, "--dangling")? {
        cfg.dangling_policy = match d_str {
            "personalization" => DanglingPolicy::Personalization,
            "uniform" => DanglingPolicy::Uniform,
            other => {
                return Err(AmlgraphError::invalid_param(
                    "--dangling",
                    format!("expected `personalization` or `uniform`, got `{other}`"),
                ));
            }
        };
    }
    Ok(cfg)
}

fn cmd_pagerank(args: &[String]) -> Result<JsonValue> {
    let graph = load_graph(args)?;
    let cfg = parse_pagerank_config(args)?;
    let top = parse_usize_opt(args, "--top", 10)?;
    let res = PageRankSolver::pagerank(&graph, &cfg)?;
    Ok(pagerank_to_json(&graph, &res, top, false))
}

fn cmd_ppr(args: &[String]) -> Result<JsonValue> {
    let graph = load_graph(args)?;
    let cfg = parse_pagerank_config(args)?;
    let top = parse_usize_opt(args, "--top", 10)?;
    let seeds_raw = require_opt(args, "--seeds")?;
    let seeds = parse_seeds(&graph, seeds_raw)?;
    let res = PageRankSolver::personalized_pagerank(&graph, &seeds, &cfg)?;
    Ok(pagerank_to_json(&graph, &res, top, false))
}

fn cmd_iforest(args: &[String]) -> Result<JsonValue> {
    let input = require_opt(args, "--input")?;
    let cols_raw = require_opt(args, "--columns")?;
    let columns: Vec<&str> = cols_raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let matrix = read_feature_matrix_csv(input, &columns, false)?;

    let mut cfg = IForestConfig::default();
    cfg.num_trees = parse_usize_opt(args, "--trees", cfg.num_trees)?;
    cfg.subsample_size = parse_usize_opt(args, "--subsample", cfg.subsample_size)?;
    cfg.seed = parse_u64_opt(args, "--seed", cfg.seed)?;
    cfg.num_threads = parse_usize_opt(args, "--threads", cfg.num_threads)?;
    if has_flag(args, "--exact-harmonic") {
        cfg.harmonic_mode = HarmonicMode::ExactHarmonic;
    }
    if let Some(eta_raw) = get_opt(args, "--contamination")? {
        cfg.contamination = Some(eta_raw.parse::<f64>().map_err(|_| {
            AmlgraphError::invalid_param("--contamination", format!("invalid f64 `{eta_raw}`"))
        })?);
    }
    let top = parse_usize_opt(args, "--top", 10)?;

    let forest = IsolationForest::fit(&matrix, cfg)?;
    let report = forest.score_matrix(&matrix)?;
    Ok(iforest_summary_json(&forest, &report, None, top, false))
}

fn cmd_pipeline(args: &[String]) -> Result<JsonValue> {
    let graph = load_graph(args)?;
    let threads = parse_usize_opt(args, "--threads", 0)?;
    let seeds = match get_opt(args, "--seeds")? {
        Some(raw) => parse_seeds(&graph, raw)?,
        None => Vec::new(),
    };
    let mut feat_cfg = FeaturePipelineConfig {
        standardize: has_flag(args, "--standardize"),
        ..FeaturePipelineConfig::default()
    };
    feat_cfg.pagerank.num_threads = threads;
    let matrix = AccountFeatureBuilder::build_feature_matrix(&graph, &seeds, &feat_cfg)?;

    let mut if_cfg = IForestConfig {
        num_threads: threads,
        ..IForestConfig::default()
    };
    if_cfg.num_trees = parse_usize_opt(args, "--trees", if_cfg.num_trees)?;
    let top = parse_usize_opt(args, "--top", 10)?;

    let forest = IsolationForest::fit(&matrix, if_cfg)?;
    let report = forest.score_matrix(&matrix)?;
    let flagged_count = report.flagged.iter().filter(|&&f| f).count();

    Ok(JsonValue::Object(vec![
        (
            "num_accounts".to_string(),
            JsonValue::UInt(graph.num_vertices() as u64),
        ),
        (
            "num_transactions".to_string(),
            JsonValue::UInt(graph.num_edges() as u64),
        ),
        (
            "num_features".to_string(),
            JsonValue::UInt(matrix.num_cols() as u64),
        ),
        (
            "flagged_accounts".to_string(),
            JsonValue::UInt(flagged_count as u64),
        ),
        (
            "top_anomalous_accounts".to_string(),
            JsonValue::Array(
                report
                    .top_k(top)
                    .into_iter()
                    .map(|(v, score)| {
                        JsonValue::Object(vec![
                            (
                                "account".to_string(),
                                JsonValue::Str(
                                    graph.account_id(v).unwrap_or("unknown").to_string(),
                                ),
                            ),
                            ("vertex".to_string(), JsonValue::UInt(v as u64)),
                            ("anomaly_score".to_string(), JsonValue::Float(score)),
                            (
                                "mean_path_length".to_string(),
                                JsonValue::Float(report.mean_path_lengths[v]),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
    ]))
}
