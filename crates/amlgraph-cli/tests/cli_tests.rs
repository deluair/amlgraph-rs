//! CLI integration tests for the zero-dependency `amlgraph` binary.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn amlgraph_bin() -> &'static str {
    env!("CARGO_BIN_EXE_amlgraph")
}

fn unique_temp_path(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    env::temp_dir().join(format!(
        "amlgraph_cli_test_{}_{}_{}",
        std::process::id(),
        nanos,
        name
    ))
}

fn write_sample_graph_csv(path: &PathBuf) {
    let mut csv = String::from("src,dst,amount,timestamp\n");
    // Planted fan-in smurfing ring into ACCT_HUB
    csv.push_str("MULE_1,ACCT_HUB,9200.0,1000\n");
    csv.push_str("MULE_2,ACCT_HUB,9400.0,2000\n");
    csv.push_str("MULE_3,ACCT_HUB,9600.0,3000\n");
    // Planted 3-cycle
    csv.push_str("CYC_A,CYC_B,25000.0,4000\n");
    csv.push_str("CYC_B,CYC_C,24000.0,5000\n");
    csv.push_str("CYC_C,CYC_A,23000.0,6000\n");
    // Planted 3-hop layering chain
    csv.push_str("LAY_0,LAY_1,50000.0,7000\n");
    csv.push_str("LAY_1,LAY_2,47500.0,8000\n");
    csv.push_str("LAY_2,LAY_3,45125.0,9000\n");
    // Commercial background flows across magnitudes
    for i in 0..40_usize {
        let src = format!("BIZ_{}", i % 10);
        let dst = format!("BIZ_{}", (i + 3) % 10);
        let amt = 10.0_f64.powf(1.2 + 0.08 * (i as f64));
        let ts = 20_000 + (i as i64) * 500;
        csv.push_str(&format!("{src},{dst},{amt:.2},{ts}\n"));
    }
    fs::write(path, csv).expect("write sample graph csv");
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(amlgraph_bin())
        .args(args)
        .output()
        .expect("spawn amlgraph")
}

#[test]
fn cli_help_and_version_succeed() {
    let help = run_cli(&["help"]);
    assert!(help.status.success(), "help failed: {:?}", help);
    let help_out = String::from_utf8_lossy(&help.stdout);
    assert!(help_out.contains("PRODUCTION COMMANDS"));
    assert!(help_out.contains("estimate"));
    assert!(help_out.contains("parity"));
    assert!(help_out.contains("bench"));
    assert!(help_out.contains("demo"));

    let ver = run_cli(&["version"]);
    assert!(ver.status.success(), "version failed: {:?}", ver);
    let ver_out = String::from_utf8_lossy(&ver.stdout);
    assert!(ver_out.contains("\"name\": \"amlgraph\""));
    assert!(ver_out.contains("\"dependencies\": 0"));
}

#[test]
fn cli_demo_runs_and_writes_json_output() {
    let out_json = unique_temp_path("demo.json");
    let out_str = out_json.to_str().expect("utf8 path");

    let output = run_cli(&[
        "demo",
        "--threads",
        "2",
        "--trees",
        "50",
        "--output",
        out_str,
    ]);
    assert!(
        output.status.success(),
        "demo failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("amlgraph-rs — Bank Payment Graph Analytics & Forensics Demo"));
    assert!(stdout.contains("Benford D1:"));
    assert!(stdout.contains("Structuring:"));
    assert!(stdout.contains("PageRank:"));
    assert!(stdout.contains("iForest:"));

    let json_text = fs::read_to_string(&out_json).expect("read demo output json");
    assert!(json_text.contains("\"command\": \"demo\""));
    assert!(json_text.contains("\"topological_cycles\""));
    let _ = fs::remove_file(&out_json);
}

#[test]
fn cli_estimate_parity_and_bench_on_graph_csv() {
    let csv_path = unique_temp_path("graph.csv");
    let est_json = unique_temp_path("estimate.json");
    let par_json = unique_temp_path("parity.json");
    write_sample_graph_csv(&csv_path);

    let csv_str = csv_path.to_str().expect("utf8");
    let est_str = est_json.to_str().expect("utf8");
    let par_str = par_json.to_str().expect("utf8");

    // 1. estimate
    let est = run_cli(&[
        "estimate",
        "--input",
        csv_str,
        "--threads",
        "2",
        "--trees",
        "40",
        "--seeds",
        "ACCT_HUB:1.0",
        "--output",
        est_str,
    ]);
    assert!(
        est.status.success(),
        "estimate failed: stderr={}",
        String::from_utf8_lossy(&est.stderr)
    );
    let est_stdout = String::from_utf8_lossy(&est.stdout);
    assert!(est_stdout.contains("\"command\": \"estimate\""));
    assert!(est_stdout.contains("\"dataset_mode\": \"transaction_graph\""));
    assert!(est_stdout.contains("\"fan_in_count\": 1"));
    assert!(fs::read_to_string(&est_json)
        .expect("read est json")
        .contains("\"iforest\""));

    // 2. parity
    let par = run_cli(&[
        "parity",
        "--input",
        csv_str,
        "--threads",
        "2",
        "--trees",
        "40",
        "--output",
        par_str,
    ]);
    assert!(
        par.status.success(),
        "parity failed: stderr={}",
        String::from_utf8_lossy(&par.stderr)
    );
    let par_stdout = String::from_utf8_lossy(&par.stdout);
    assert!(par_stdout.contains("\"command\": \"parity\""));
    assert!(par_stdout.contains("\"load_ms\""));
    assert!(par_stdout.contains("\"timings_ms\""));
    assert!(par_stdout.contains("\"temporal_cycles\""));
    assert!(par_stdout.contains("\"scores\""));
    assert!(fs::read_to_string(&par_json)
        .expect("read par json")
        .contains("\"digits\""));

    // 3. bench on CSV
    let bench_csv = run_cli(&[
        "bench",
        "--input",
        csv_str,
        "--runs",
        "2",
        "--warmup",
        "1",
        "--trees",
        "30",
        "--threads",
        "2",
    ]);
    assert!(
        bench_csv.status.success(),
        "bench csv failed: stderr={}",
        String::from_utf8_lossy(&bench_csv.stderr)
    );
    let bench_out = String::from_utf8_lossy(&bench_csv.stdout);
    assert!(bench_out.contains("\"command\": \"bench\""));
    assert!(bench_out.contains("\"median_ms\""));
    assert!(bench_out.contains("\"edges_per_sec\""));

    // 4. bench on synthetic generator
    let bench_syn = run_cli(&[
        "bench",
        "--input",
        "synthetic",
        "--vertices",
        "200",
        "--edges",
        "1000",
        "--runs",
        "2",
        "--trees",
        "20",
        "--threads",
        "2",
    ]);
    assert!(
        bench_syn.status.success(),
        "bench synthetic failed: stderr={}",
        String::from_utf8_lossy(&bench_syn.stderr)
    );
    let syn_out = String::from_utf8_lossy(&bench_syn.stdout);
    assert!(syn_out.contains("\"dataset_mode\": \"synthetic_scale_V200_E1000\""));

    let _ = fs::remove_file(&csv_path);
    let _ = fs::remove_file(&est_json);
    let _ = fs::remove_file(&par_json);
}

#[test]
fn cli_specialized_subcommands_succeed() {
    let csv_path = unique_temp_path("spec.csv");
    write_sample_graph_csv(&csv_path);
    let csv_str = csv_path.to_str().expect("utf8");

    for args in [
        vec!["benford", "--input", csv_str, "--column", "amount"],
        vec![
            "structuring",
            "--input",
            csv_str,
            "--timestamp",
            "timestamp",
        ],
        vec![
            "motifs",
            "--input",
            csv_str,
            "--timestamp",
            "timestamp",
            "--mode",
            "topological",
        ],
        vec!["pagerank", "--input", csv_str, "--weights", "amount"],
        vec!["ppr", "--input", csv_str, "--seeds", "ACCT_HUB:1.0"],
        vec![
            "iforest",
            "--input",
            csv_str,
            "--columns",
            "amount,timestamp",
            "--trees",
            "20",
            "--subsample",
            "16",
        ],
        vec![
            "pipeline",
            "--input",
            csv_str,
            "--timestamp",
            "timestamp",
            "--trees",
            "20",
            "--standardize",
        ],
    ] {
        let out = run_cli(&args);
        assert!(
            out.status.success(),
            "subcommand {:?} failed: stderr={}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let _ = fs::remove_file(&csv_path);
}

#[test]
fn cli_invalid_arguments_and_missing_inputs_return_nonzero_exit() {
    let csv_path = unique_temp_path("bad_args.csv");
    write_sample_graph_csv(&csv_path);
    let csv_str = csv_path.to_str().expect("utf8");

    let bad_invocations: Vec<Vec<&str>> = vec![
        vec!["unknown_cmd"],
        vec!["estimate"],          // missing --input
        vec!["parity", "--input"], // missing flag value
        vec![
            "estimate",
            "--input",
            "/tmp/nonexistent_amlgraph_input_999.csv",
        ],
        vec!["bench", "--input", "synthetic", "--runs", "0"],
        vec!["bench", "--input", "synthetic", "--vertices", "4"], // < 32
        vec!["pagerank", "--input", csv_str, "--damping", "1.5"],
        vec!["pagerank", "--input", csv_str, "--weights", "invalid_mode"],
        vec!["ppr", "--input", csv_str, "--seeds", "UNKNOWN_ACCOUNT_XYZ"],
        vec!["motifs", "--input", csv_str, "--mode", "bogus"],
        vec!["benford", "--input", csv_str, "--column", "no_such_col"],
        vec![
            "iforest",
            "--input",
            csv_str,
            "--columns",
            "amount,timestamp",
            "--trees",
            "not_a_number",
        ],
    ];

    for args in bad_invocations {
        let out = run_cli(&args);
        assert!(
            !out.status.success(),
            "expected failure for {:?}, got success stdout={}",
            args,
            String::from_utf8_lossy(&out.stdout)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected `error:` on stderr for {:?}, got: {}",
            args,
            stderr
        );
    }

    let _ = fs::remove_file(&csv_path);
}
