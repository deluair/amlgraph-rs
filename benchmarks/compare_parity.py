#!/usr/bin/env python3
"""Parity and performance comparison harness: Rust amlgraph (--release) vs Python oracle.

Executes the compiled Rust release CLI and bench_python.py in isolated subprocesses
(capturing exact per-process peak RSS MB via os.wait4), compares every numerical output
against the strict parity targets:
  - PageRank & Personalized PageRank: max_abs_diff <= 1e-10 (full vector on parity & CMS,
    top-20 & dangling mass on scale)
  - Structuring (fan-in / fan-out): exact integer counts, accounts, windows, edge counts,
    and amount/intensity <= 1e-10
  - Motifs (topological cycles, temporal cycles, layering chains): exact integer counts
  - Benford D1/D2/D12 + Mantissa Arc: exact digit counts/DOF/conformity, chi2/G/MAD/Z/p <= 1e-10
  - Isolation Forest: exact c(psi) <= 1e-12 + cross-PRNG rank/distribution diagnostics

Prints a clean JSON parity + speedup summary and writes benchmarks/parity_summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import stats

TOL_PAGERANK = 1.0e-10
TOL_BENFORD = 1.0e-10
TOL_STRUCTURING_FLOAT = 1.0e-10
TOL_C_PSI = 1.0e-12


def _rss_mb_from_rusage(ru_maxrss: int) -> float:
    if sys.platform == "darwin":
        return float(ru_maxrss) / (1024.0 * 1024.0)
    return float(ru_maxrss) / 1024.0


def run_with_rss(cmd: list[str]) -> tuple[str, str, float, float]:
    """Run subprocess with temp-file stdio (prevents 64 KB pipe deadlock), returning (stdout, stderr, wall_ms, peak_rss_mb)."""
    with (
        tempfile.TemporaryFile(mode="w+", encoding="utf-8") as out_f,
        tempfile.TemporaryFile(mode="w+", encoding="utf-8") as err_f,
    ):
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=out_f, stderr=err_f, text=True)
        _, status, ru = os.wait4(proc.pid, 0)
        wall_ms = (time.perf_counter() - t0) * 1_000.0
        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read()
        stderr = err_f.read()
    rc = os.waitstatus_to_exitcode(status)
    if rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}\nstderr:\n{stderr}")
    return stdout, stderr, wall_ms, _rss_mb_from_rusage(ru.ru_maxrss)


def resolve_rust_bin(repo_root: Path) -> Path:
    env_target = os.environ.get("CARGO_TARGET_DIR")
    candidates = []
    if env_target:
        candidates.append(Path(env_target) / "release" / "amlgraph")
    candidates.append(repo_root / "target" / "release" / "amlgraph")
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    subprocess.run(["cargo", "build", "--release", "--bin", "amlgraph"], cwd=repo_root, check=True)
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError("Could not locate compiled release binary `amlgraph`")


def _max_abs(a: float, b: float) -> float:
    return abs(float(a) - float(b))


def compare_benford(rust_b: dict[str, object], py_b: dict[str, object]) -> dict[str, object]:
    exact_counts_ok = (
        rust_b["total_input"] == py_b["total_input"]
        and rust_b["used_count"] == py_b["used_count"]
        and rust_b["excluded_non_finite"] == py_b["excluded_non_finite"]
        and rust_b["excluded_non_positive"] == py_b["excluded_non_positive"]
        and rust_b["excluded_below_min"] == py_b["excluded_below_min"]
    )
    tests_report: dict[str, object] = {}
    overall_max_diff = 0.0
    all_ok = exact_counts_ok

    for key in ("first_digit", "second_digit", "first_two_digits"):
        rt = rust_b[key]
        pt = py_b[key]
        assert isinstance(rt, dict) and isinstance(pt, dict)
        meta_ok = (
            rt["n_valid"] == pt["n_valid"]
            and rt["degrees_of_freedom"] == pt["degrees_of_freedom"]
            and rt["conformity"] == pt["conformity"]
        )
        stat_diffs = {
            "chi2_stat": _max_abs(rt["chi2_stat"], pt["chi2_stat"]),
            "chi2_pvalue": _max_abs(rt["chi2_pvalue"], pt["chi2_pvalue"]),
            "g_stat": _max_abs(rt["g_stat"], pt["g_stat"]),
            "g_pvalue": _max_abs(rt["g_pvalue"], pt["g_pvalue"]),
            "mad": _max_abs(rt["mad"], pt["mad"]),
        }
        digit_max_count_diff = 0
        digit_max_float_diff = 0.0
        if "digits" in rt and "digits" in pt:
            rd = rt["digits"]
            pd_ = pt["digits"]
            assert isinstance(rd, list) and isinstance(pd_, list)
            if len(rd) != len(pd_):
                meta_ok = False
            else:
                for x, y in zip(rd, pd_):
                    digit_max_count_diff = max(
                        digit_max_count_diff,
                        abs(int(x["observed_count"]) - int(y["observed_count"])),
                    )
                    for fk in ("expected_count", "observed_prop", "expected_prop", "deviation", "z_statistic", "z_pvalue"):
                        digit_max_float_diff = max(digit_max_float_diff, _max_abs(x[fk], y[fk]))

        test_max = max(max(stat_diffs.values()), digit_max_float_diff)
        overall_max_diff = max(overall_max_diff, test_max)
        passed = meta_ok and digit_max_count_diff == 0 and test_max <= TOL_BENFORD
        all_ok = all_ok and passed
        tests_report[key] = {
            "pass": passed,
            "meta_exact": meta_ok,
            "digit_max_count_diff": digit_max_count_diff,
            "max_abs_diff": test_max,
            "stat_diffs": stat_diffs,
        }

    rm = rust_b["mantissa_arc"]
    pm = py_b["mantissa_arc"]
    assert isinstance(rm, dict) and isinstance(pm, dict)
    arc_diffs = {
        k: _max_abs(rm[k], pm[k])
        for k in ("l2_stat", "rayleigh_pvalue", "mean_mantissa", "variance_mantissa", "order_of_magnitude")
    }
    arc_max = max(arc_diffs.values())
    arc_pass = rm["n_valid"] == pm["n_valid"] and arc_max <= TOL_BENFORD
    overall_max_diff = max(overall_max_diff, arc_max)
    all_ok = all_ok and arc_pass

    return {
        "pass": all_ok,
        "tolerance": TOL_BENFORD,
        "exact_input_counts": exact_counts_ok,
        "max_abs_diff": overall_max_diff,
        "tests": tests_report,
        "mantissa_arc": {"pass": arc_pass, "max_abs_diff": arc_max, "diffs": arc_diffs},
    }


def compare_structuring(rust_s: dict[str, object], py_s: dict[str, object]) -> dict[str, object]:
    exact_band = rust_s["total_band_edges_scanned"] == py_s["total_band_edges_scanned"]
    exact_counts = (
        rust_s["fan_in_count"] == py_s["fan_in_count"]
        and rust_s["fan_out_count"] == py_s["fan_out_count"]
    )
    max_float_diff = 0.0
    exact_alerts = True

    if "fan_in_alerts" in rust_s and "fan_in_alerts" in py_s:
        for key in ("fan_in_alerts", "fan_out_alerts"):
            ra = rust_s[key]
            pa = py_s[key]
            assert isinstance(ra, list) and isinstance(pa, list)
            if len(ra) != len(pa):
                exact_alerts = False
                continue
            r_map = {a["account"]: a for a in ra}
            p_map = {a["account"]: a for a in pa}
            if set(r_map.keys()) != set(p_map.keys()):
                exact_alerts = False
                continue
            for acct, rx in r_map.items():
                px = p_map[acct]
                for ik in ("tx_count", "distinct_counterparties", "total_qualifying_edges", "window_start", "window_end"):
                    if rx[ik] != px[ik]:
                        exact_alerts = False
                for fk in ("total_amount", "mean_amount", "intensity_score"):
                    max_float_diff = max(max_float_diff, _max_abs(rx[fk], px[fk]))

    passed = exact_band and exact_counts and exact_alerts and max_float_diff <= TOL_STRUCTURING_FLOAT
    return {
        "pass": passed,
        "exact_band_edges": exact_band,
        "exact_alert_counts": exact_counts,
        "exact_alert_details": exact_alerts,
        "rust_fan_in_count": rust_s["fan_in_count"],
        "py_fan_in_count": py_s["fan_in_count"],
        "rust_fan_out_count": rust_s["fan_out_count"],
        "py_fan_out_count": py_s["fan_out_count"],
        "max_abs_diff": max_float_diff,
    }


def compare_motifs(rust_m: dict[str, object], py_m: dict[str, object]) -> dict[str, object]:
    def check_cycle(r_obj: dict[str, object] | None, p_obj: dict[str, object] | None) -> dict[str, object]:
        if r_obj is None or p_obj is None:
            return {"pass": True, "skipped": True}
        r_by = {int(x["length"]): int(x["count"]) for x in r_obj["count_by_length"]}  # type: ignore[index]
        p_by = {int(x["length"]): int(x["count"]) for x in p_obj["count_by_length"]}  # type: ignore[index]
        ok = (
            r_obj["total_cycles"] == p_obj["total_cycles"]
            and r_obj["truncated"] == p_obj["truncated"]
            and r_by == p_by
        )
        return {
            "pass": ok,
            "rust_total": r_obj["total_cycles"],
            "py_total": p_obj["total_cycles"],
            "rust_by_length": r_by,
            "py_by_length": p_by,
            "rust_truncated": r_obj["truncated"],
            "py_truncated": p_obj["truncated"],
        }

    topo = check_cycle(rust_m.get("topological_cycles"), py_m.get("topological_cycles"))  # type: ignore[arg-type]
    temp = check_cycle(rust_m.get("temporal_cycles"), py_m.get("temporal_cycles"))  # type: ignore[arg-type]

    rl = rust_m["layering_chains"]
    pl = py_m["layering_chains"]
    assert isinstance(rl, dict) and isinstance(pl, dict)
    r_h = {int(x["hops"]): int(x["count"]) for x in rl["count_by_hops"]}
    p_h = {int(x["hops"]): int(x["count"]) for x in pl["count_by_hops"]}
    lay_ok = (
        rl["total_chains"] == pl["total_chains"]
        and rl["truncated"] == pl["truncated"]
        and r_h == p_h
    )
    lay = {
        "pass": lay_ok,
        "rust_total": rl["total_chains"],
        "py_total": pl["total_chains"],
        "rust_by_hops": r_h,
        "py_by_hops": p_h,
        "rust_truncated": rl["truncated"],
        "py_truncated": pl["truncated"],
    }
    return {
        "pass": bool(topo["pass"] and temp["pass"] and lay["pass"]),
        "topological_cycles": topo,
        "temporal_cycles": temp,
        "layering_chains": lay,
    }


def compare_pagerank(
    rust_pr: dict[str, object],
    py_pr: dict[str, object],
    rust_accts: list[str] | None,
    py_accts: list[str] | None,
) -> dict[str, object]:
    dangling_diff = _max_abs(rust_pr["dangling_mass"], py_pr["dangling_mass"])
    sum_diff = _max_abs(rust_pr["sum_scores"], py_pr["sum_scores"])
    iter_diff = abs(int(rust_pr["iterations"]) - int(py_pr["iterations"]))

    if "scores" in rust_pr and "scores" in py_pr and rust_accts is not None and py_accts is not None:
        r_map = dict(zip(rust_accts, rust_pr["scores"]))  # type: ignore[arg-type]
        p_map = dict(zip(py_accts, py_pr["scores"]))  # type: ignore[arg-type]
        same_keys = set(r_map.keys()) == set(p_map.keys())
        keys = sorted(r_map.keys())
        rv = np.array([r_map[k] for k in keys], dtype=np.float64)
        pv = np.array([p_map[k] for k in keys], dtype=np.float64)
        diffs = np.abs(rv - pv)
        max_abs_diff = float(np.max(diffs))
        l1_diff = float(np.sum(diffs))
        mode = "full_vector"
        passed = same_keys and max_abs_diff <= TOL_PAGERANK and l1_diff <= TOL_PAGERANK
    else:
        r_top = {x["account"]: float(x["score"]) for x in rust_pr["top_accounts"]}  # type: ignore[index]
        p_top = {x["account"]: float(x["score"]) for x in py_pr["top_accounts"]}  # type: ignore[index]
        common = set(r_top.keys()) & set(p_top.keys())
        max_abs_diff = max((abs(r_top[k] - p_top[k]) for k in common), default=float("inf"))
        l1_diff = sum(abs(r_top[k] - p_top[k]) for k in common)
        mode = f"top_{len(common)}_accounts"
        passed = (
            len(common) >= min(10, len(p_top))
            and max_abs_diff <= TOL_PAGERANK
            and dangling_diff <= TOL_PAGERANK
        )

    return {
        "pass": passed,
        "tolerance": TOL_PAGERANK,
        "comparison_mode": mode,
        "max_abs_diff": max_abs_diff,
        "l1_diff": l1_diff,
        "dangling_mass_diff": dangling_diff,
        "sum_scores_diff": sum_diff,
        "rust_iterations": int(rust_pr["iterations"]),
        "py_iterations": int(py_pr["iterations"]),
        "iteration_diff": iter_diff,
    }


def compare_iforest(rust_if: dict[str, object], py_if: dict[str, object]) -> dict[str, object]:
    c_psi_diff = _max_abs(rust_if["c_psi"], py_if["c_psi"])
    exact_shape = (
        rust_if["num_rows"] == py_if["num_rows"]
        and rust_if["num_trees"] == py_if["num_trees"]
        and rust_if["effective_subsample_size"] == py_if["effective_subsample_size"]
    )
    mean_diff = _max_abs(rust_if["mean_score"], py_if["mean_score"])
    spearman_r: float | None = None
    if "scores" in rust_if and "scores" in py_if:
        rs = np.asarray(rust_if["scores"], dtype=np.float64)
        ps = np.asarray(py_if["scores"], dtype=np.float64)
        res = stats.spearmanr(rs, ps)
        spearman_r = float(res.statistic)

    passed = exact_shape and c_psi_diff <= TOL_C_PSI and mean_diff <= 0.05
    if spearman_r is not None:
        passed = passed and spearman_r >= 0.85

    return {
        "pass": passed,
        "note": "Cross-PRNG validation (Rust Xoshiro256++ vs sklearn IsolationForest); exact c_psi + distribution/rank correlation",
        "exact_shape": exact_shape,
        "c_psi_diff": c_psi_diff,
        "rust_mean_score": float(rust_if["mean_score"]),
        "py_mean_score": float(py_if["mean_score"]),
        "mean_score_diff": mean_diff,
        "rust_flagged_count": int(rust_if["flagged_count"]),
        "py_flagged_count": int(py_if["flagged_count"]),
        "spearman_rank_corr": spearman_r,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    bench_dir = Path(__file__).resolve().parent
    bench_py = os.environ.get("BENCH_PY", sys.executable)

    parser = argparse.ArgumentParser(description="Compare Rust amlgraph vs Python oracle parity and speed.")
    parser.add_argument("--data-dir", type=Path, default=bench_dir / "data")
    parser.add_argument("--output", type=Path, default=bench_dir / "parity_summary.json")
    parser.add_argument("--python-results", type=Path, default=bench_dir / "python_results.json")
    parser.add_argument("--scale-runs", type=int, default=3)
    parser.add_argument("--trees", type=int, default=200)
    args = parser.parse_args()

    rust_bin = resolve_rust_bin(repo_root)
    meta = json.loads((args.data_dir / "metadata.json").read_text(encoding="utf-8"))
    real_dir = Path(os.environ.get("REAL_DATA_DIR", "")) if os.environ.get("REAL_DATA_DIR") else None

    py_combined: dict[str, object] = {
        "engine": "python",
        "datasets": {},
    }
    parity_summary: dict[str, object] = {
        "rust_binary": str(rust_bin),
        "python_binary": bench_py,
        "tolerances": {
            "pagerank_ppr": TOL_PAGERANK,
            "benford": TOL_BENFORD,
            "structuring_float": TOL_STRUCTURING_FLOAT,
            "iforest_c_psi": TOL_C_PSI,
        },
        "datasets": {},
    }
    all_passed = True

    with tempfile.TemporaryDirectory(prefix="amlgraph_parity_") as tmp_s:
        tmp = Path(tmp_s)

        def run_py_isolated(dataset_key: str, json_name: str, extra_args: list[str]) -> tuple[dict[str, object], float, float]:
            out_p = tmp / f"py_{json_name}.json"
            cmd = [
                bench_py,
                str(bench_dir / "bench_python.py"),
                "--data-dir",
                str(args.data_dir),
                "--datasets",
                dataset_key,
                "--trees",
                str(args.trees),
                "--output",
                str(out_p),
                *extra_args,
            ]
            _, _, wall_ms, rss_mb = run_with_rss(cmd)
            data = json.loads(out_p.read_text(encoding="utf-8"))
            if "python_version" not in py_combined:
                for k in ("python_version", "numpy_version", "scipy_version", "pandas_version", "sklearn_version"):
                    py_combined[k] = data[k]
            ds_map = data["datasets"]
            entry = next(iter(ds_map.values()))
            entry["subprocess_wall_ms"] = wall_ms
            entry["subprocess_peak_rss_mb"] = rss_mb
            py_combined["datasets"][entry["name"]] = entry  # type: ignore[index]
            return entry, wall_ms, rss_mb

        # 1. Parity synthetic graph dataset (V=2,000, E=10,000)
        p_csv = args.data_dir / "parity.csv"
        p_seeds = meta["parity"]["canonical_ppr_seeds"]
        r_parity_out = tmp / "rust_parity.json"
        _, _, r_p_wall, r_p_rss = run_with_rss(
            [
                str(rust_bin),
                "parity",
                "--input",
                str(p_csv),
                "--seeds",
                p_seeds,
                "--trees",
                str(args.trees),
                "--output",
                str(r_parity_out),
            ]
        )
        r_parity = json.loads(r_parity_out.read_text(encoding="utf-8"))
        py_p_entry, py_p_wall, py_p_rss = run_py_isolated("parity", "parity", ["--parity-runs", "1"])
        py_p_res = py_p_entry["results"]

        p_cmp = {
            "benford": compare_benford(r_parity["benford"], py_p_res["benford"]),
            "structuring": compare_structuring(r_parity["structuring"], py_p_res["structuring"]),
            "motifs": compare_motifs(r_parity["motifs"], py_p_res["motifs"]),
            "pagerank": compare_pagerank(
                r_parity["pagerank"], py_p_res["pagerank"], r_parity["account_ids"], py_p_res["account_ids"]
            ),
            "ppr": compare_pagerank(
                r_parity["ppr"]["result"], py_p_res["ppr"]["result"], r_parity["account_ids"], py_p_res["account_ids"]
            ),
            "iforest": compare_iforest(r_parity["iforest"], py_p_res["iforest"]),
        }
        p_ok = all(v["pass"] for v in p_cmp.values())
        all_passed = all_passed and p_ok
        r_p_compute = float(r_parity["timings_ms"]["total_compute_ms"])
        r_p_load = float(r_parity["load_ms"])
        py_p_compute = float(py_p_entry["median_ms"])
        py_p_load = float(py_p_entry["cold_load_ms"])
        parity_summary["datasets"]["parity"] = {  # type: ignore[index]
            "pass": p_ok,
            "rust_load_ms": r_p_load,
            "rust_compute_ms": r_p_compute,
            "rust_cold_total_ms": float(r_parity["elapsed_ms"]),
            "rust_wall_ms": r_p_wall,
            "rust_peak_rss_mb": r_p_rss,
            "python_load_ms": py_p_load,
            "python_compute_ms": py_p_compute,
            "python_cold_total_ms": float(py_p_entry["cold_total_ms"]),
            "python_wall_ms": py_p_wall,
            "python_peak_rss_mb": py_p_rss,
            "speedup_compute_x": py_p_compute / r_p_compute,
            "speedup_cold_total_x": float(py_p_entry["cold_total_ms"]) / float(r_parity["elapsed_ms"]),
            "speedup_wall_x": py_p_wall / r_p_wall,
            "checks": p_cmp,
        }

        # 2. Scale synthetic graph dataset (V=100,000, E=1,000,000)
        s_csv = args.data_dir / "scale.csv"
        s_seeds = meta["scale"]["canonical_ppr_seeds"]
        r_scale_bench_out = tmp / "rust_scale_bench.json"
        _, _, r_s_wall, r_s_rss = run_with_rss(
            [
                str(rust_bin),
                "bench",
                "--input",
                str(s_csv),
                "--seeds",
                s_seeds,
                "--runs",
                str(args.scale_runs),
                "--trees",
                str(args.trees),
                "--output",
                str(r_scale_bench_out),
            ]
        )
        r_scale_bench = json.loads(r_scale_bench_out.read_text(encoding="utf-8"))
        # Run estimate once on scale.csv for full top-20 PR/PPR/Benford/structuring/motif parity verification.
        r_scale_est_out = tmp / "rust_scale_est.json"
        run_with_rss(
            [
                str(rust_bin),
                "estimate",
                "--input",
                str(s_csv),
                "--seeds",
                s_seeds,
                "--trees",
                str(args.trees),
                "--top",
                "20",
                "--output",
                str(r_scale_est_out),
            ]
        )
        r_scale_est = json.loads(r_scale_est_out.read_text(encoding="utf-8"))
        py_s_entry, py_s_wall, py_s_rss = run_py_isolated("scale", "scale", ["--scale-runs", str(args.scale_runs)])
        py_s_res = py_s_entry["results"]

        s_cmp = {
            "benford": compare_benford(r_scale_est["benford"], py_s_res["benford"]),
            "structuring": compare_structuring(r_scale_est["structuring"], py_s_res["structuring"]),
            "motifs": compare_motifs(r_scale_est["motifs"], py_s_res["motifs"]),
            "pagerank": compare_pagerank(r_scale_est["pagerank"], py_s_res["pagerank"], None, None),
            "ppr": compare_pagerank(r_scale_est["ppr"]["result"], py_s_res["ppr"]["result"], None, None),
            "iforest": compare_iforest(r_scale_est["iforest"], py_s_res["iforest"]),
        }
        s_ok = all(v["pass"] for v in s_cmp.values())
        all_passed = all_passed and s_ok
        r_s_med = float(r_scale_bench["median_ms"])
        py_s_med = float(py_s_entry["median_ms"])
        py_combined["scale_ms_median"] = py_s_med
        r_stages = r_scale_bench["stage_timings"]
        py_stages = py_s_entry["stage_timings"]
        stage_speedups = {}
        for sk in ("benford", "structuring", "motifs", "pagerank", "ppr", "features", "iforest_fit", "iforest_score", "total_compute"):
            if sk in r_stages and sk in py_stages and float(r_stages[sk]["median_ms"]) > 0:
                stage_speedups[sk] = {
                    "rust_ms": float(r_stages[sk]["median_ms"]),
                    "python_ms": float(py_stages[sk]["median_ms"]),
                    "speedup_x": float(py_stages[sk]["median_ms"]) / float(r_stages[sk]["median_ms"]),
                }
        parity_summary["datasets"]["scale"] = {  # type: ignore[index]
            "pass": s_ok,
            "runs": args.scale_runs,
            "rust_cold_total_ms": float(r_scale_bench["cold_total_ms"]),
            "rust_cold_load_ms": float(r_scale_bench["cold_load_ms"]),
            "rust_median_compute_ms": r_s_med,
            "rust_wall_ms": r_s_wall,
            "rust_peak_rss_mb": r_s_rss,
            "rust_edges_per_sec": float(r_scale_bench["edges_per_sec"]),
            "python_cold_total_ms": float(py_s_entry["cold_total_ms"]),
            "python_cold_load_ms": float(py_s_entry["cold_load_ms"]),
            "python_median_compute_ms": py_s_med,
            "python_wall_ms": py_s_wall,
            "python_peak_rss_mb": py_s_rss,
            "python_edges_per_sec": float(py_s_entry["edges_per_sec"]),
            "speedup_compute_x": py_s_med / r_s_med,
            "speedup_cold_total_x": float(py_s_entry["cold_total_ms"]) / float(r_scale_bench["cold_total_ms"]),
            "rss_ratio_py_over_rust": (py_s_rss / r_s_rss) if r_s_rss > 0 else 0.0,
            "stage_speedups": stage_speedups,
            "checks": s_cmp,
        }

        # 3. Real empirical CMS Open Payments dataset (20,000 rows)
        if real_dir is not None and (real_dir / "cms_open_payments_real.csv").is_file():
            cms_csv = real_dir / "cms_open_payments_real.csv"
            r_cms_out = tmp / "rust_cms_parity.json"
            r_cms_bench_out = tmp / "rust_cms_bench.json"
            run_with_rss(
                [str(rust_bin), "parity", "--input", str(cms_csv), "--trees", str(args.trees), "--output", str(r_cms_out)]
            )
            _, _, _r_c_wall, r_c_rss = run_with_rss(
                [
                    str(rust_bin),
                    "bench",
                    "--input",
                    str(cms_csv),
                    "--runs",
                    "3",
                    "--trees",
                    str(args.trees),
                    "--temporal-cycles",
                    "--canonical-seed-zero",
                    "--output",
                    str(r_cms_bench_out),
                ]
            )
            r_cms = json.loads(r_cms_out.read_text(encoding="utf-8"))
            r_cms_bench = json.loads(r_cms_bench_out.read_text(encoding="utf-8"))
            py_c_entry, _py_c_wall, py_c_rss = run_py_isolated("cms", "cms", ["--real-runs", "3"])
            py_c_res = py_c_entry["results"]

            c_cmp = {
                "benford": compare_benford(r_cms["benford"], py_c_res["benford"]),
                "structuring": compare_structuring(r_cms["structuring"], py_c_res["structuring"]),
                "motifs": compare_motifs(r_cms["motifs"], py_c_res["motifs"]),
                "pagerank": compare_pagerank(
                    r_cms["pagerank"], py_c_res["pagerank"], r_cms["account_ids"], py_c_res["account_ids"]
                ),
                "ppr": compare_pagerank(
                    r_cms["ppr"]["result"], py_c_res["ppr"]["result"], r_cms["account_ids"], py_c_res["account_ids"]
                ),
                "iforest": compare_iforest(r_cms["iforest"], py_c_res["iforest"]),
            }
            c_ok = all(v["pass"] for v in c_cmp.values())
            all_passed = all_passed and c_ok
            parity_summary["datasets"]["cms_open_payments"] = {  # type: ignore[index]
                "pass": c_ok,
                "rust_median_compute_ms": float(r_cms_bench["median_ms"]),
                "rust_cold_total_ms": float(r_cms_bench["cold_total_ms"]),
                "rust_peak_rss_mb": r_c_rss,
                "python_median_compute_ms": float(py_c_entry["median_ms"]),
                "python_cold_total_ms": float(py_c_entry["cold_total_ms"]),
                "python_peak_rss_mb": py_c_rss,
                "speedup_compute_x": float(py_c_entry["median_ms"]) / float(r_cms_bench["median_ms"]),
                "speedup_cold_total_x": float(py_c_entry["cold_total_ms"]) / float(r_cms_bench["cold_total_ms"]),
                "checks": c_cmp,
            }

        # 4. Real empirical FDIC Call Reports dataset (20,000 rows)
        if real_dir is not None and (real_dir / "fdic_call_reports_real.csv").is_file():
            fdic_csv = real_dir / "fdic_call_reports_real.csv"
            r_fdic_out = tmp / "rust_fdic_parity.json"
            r_fdic_bench_out = tmp / "rust_fdic_bench.json"
            run_with_rss(
                [str(rust_bin), "parity", "--input", str(fdic_csv), "--trees", str(args.trees), "--output", str(r_fdic_out)]
            )
            _, _, _r_f_wall, r_f_rss = run_with_rss(
                [
                    str(rust_bin),
                    "bench",
                    "--input",
                    str(fdic_csv),
                    "--runs",
                    "3",
                    "--trees",
                    str(args.trees),
                    "--output",
                    str(r_fdic_bench_out),
                ]
            )
            r_fdic = json.loads(r_fdic_out.read_text(encoding="utf-8"))
            r_fdic_bench = json.loads(r_fdic_bench_out.read_text(encoding="utf-8"))
            py_f_entry, _py_f_wall, py_f_rss = run_py_isolated("fdic", "fdic", ["--real-runs", "3"])
            py_f_res = py_f_entry["results"]

            f_cmp = {
                "benford": compare_benford(r_fdic["benford"], py_f_res["benford"]),
                "iforest": compare_iforest(r_fdic["iforest"], py_f_res["iforest"]),
            }
            f_ok = all(v["pass"] for v in f_cmp.values())
            all_passed = all_passed and f_ok
            parity_summary["datasets"]["fdic_call_reports"] = {  # type: ignore[index]
                "pass": f_ok,
                "rust_median_compute_ms": float(r_fdic_bench["median_ms"]),
                "rust_cold_total_ms": float(r_fdic_bench["cold_total_ms"]),
                "rust_peak_rss_mb": r_f_rss,
                "python_median_compute_ms": float(py_f_entry["median_ms"]),
                "python_cold_total_ms": float(py_f_entry["cold_total_ms"]),
                "python_peak_rss_mb": py_f_rss,
                "speedup_compute_x": float(py_f_entry["median_ms"]) / float(r_fdic_bench["median_ms"]),
                "speedup_cold_total_x": float(py_f_entry["cold_total_ms"]) / float(r_fdic_bench["cold_total_ms"]),
                "checks": f_cmp,
            }

    parity_summary["all_pass"] = all_passed
    args.python_results.write_text(json.dumps(py_combined, indent=2) + "\n", encoding="utf-8")
    args.output.write_text(json.dumps(parity_summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(parity_summary, indent=2))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
