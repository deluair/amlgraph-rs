#!/usr/bin/env python3
"""Independent, vectorized Python reference & benchmark oracle for amlgraph-rs.

Implements all five core algorithms with NumPy, SciPy (sparse + stats + special),
pandas, and scikit-learn:
  1. Benford's Law suite (D1, D2, D12 chi2/G/MAD/Z/p-values + Mantissa Arc Test)
  2. Exact O(V+E) fan-in / fan-out structuring (smurfing near $10k CTR threshold)
  3. Bounded-length elementary cycles (vectorized scipy.sparse algebra for L<=4;
     temporal flow-preserving DFS) and pass-through layering chains
  4. Sparse power-iteration PageRank & Personalized PageRank (scipy.sparse CSR)
  5. 16-feature AML account matrix (Weber et al. 2019) + sklearn IsolationForest

Writes JSON results to benchmarks/python_results.json (or --output).
"""

from __future__ import annotations

import argparse
import bisect
import csv
import datetime as dt
import json
import math
import os
import resource
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, special, stats
from sklearn.ensemble import IsolationForest

EULER_GAMMA = 0.577215664901532860606512090082402431
EXACT_POW10 = np.array([10.0**k for k in range(23)], dtype=np.float64)

FDIC_FEATURE_COLS = [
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
]

AML_FEATURE_NAMES = [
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
]


def peak_rss_mb() -> float:
    """Return process peak RSS in MiB (platform-aware: KB on Linux, bytes on macOS)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def ms_since(t0: float) -> float:
    return (time.perf_counter() - t0) * 1_000.0


def bst_c(n: int) -> float:
    """Liu, Ting & Zhou (2008) Eq. 1 average unsuccessful BST search path length."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1) + EULER_GAMMA) - (2.0 * (n - 1) / n)


# ---------------------------------------------------------------------------
# 1. Benford's Law Forensic Suite (Nigrini 2012)
# ---------------------------------------------------------------------------

def _classify_mad(kind: str, mad: float) -> str:
    thresholds = {
        "D1": (0.0060, 0.0120, 0.0150),
        "D2": (0.0080, 0.0100, 0.0120),
        "D12": (0.0012, 0.0018, 0.0022),
    }
    close_max, accept_max, marginal_max = thresholds[kind]
    if mad <= close_max:
        return "Close conformity"
    if mad <= accept_max:
        return "Acceptable conformity"
    if mad <= marginal_max:
        return "Marginally acceptable conformity"
    return "Nonconformity"


def _extract_d12_vectorized(x: np.ndarray, l10: np.ndarray) -> np.ndarray:
    """Exact decimal first-two-digit extraction matching IEEE-754 12-sig-fig formatting."""
    n = x.shape[0]
    out = np.empty(n, dtype=np.int64)
    in_range = (x >= 1.0e-290) & (x < 1.0e290)
    exp = np.floor(l10).astype(np.int64)
    abs_exp = np.abs(exp)

    scale = np.empty(n, dtype=np.float64)
    small_e = in_range & (abs_exp < 23)
    big_e = in_range & ~small_e

    if np.any(small_e):
        e_s = exp[small_e]
        ae_s = abs_exp[small_e]
        scale[small_e] = np.where(
            e_s >= 0,
            x[small_e] / EXACT_POW10[ae_s],
            x[small_e] * EXACT_POW10[ae_s],
        )
    if np.any(big_e):
        e_b = exp[big_e].astype(np.float64)
        scale[big_e] = np.where(
            e_b >= 0,
            x[big_e] / np.power(10.0, e_b),
            x[big_e] * np.power(10.0, -e_b),
        )

    s10 = np.where(in_range, scale * 10.0, 0.0)
    floored = np.floor(s10)
    frac = s10 - floored
    fast_ok = (
        in_range
        & (s10 >= 10.000_000_01)
        & (s10 < 99.999_999_99)
        & (frac > 1.0e-8)
        & (frac < 1.0 - 1.0e-8)
    )
    out[fast_ok] = floored[fast_ok].astype(np.int64)

    # Exact decimal fallback for boundary cases (e.g., exact powers of 10).
    bad_idx = np.flatnonzero(~fast_ok)
    for idx in bad_idx:
        s = f"{float(x[idx]):.11e}"
        d1 = int(s[0])
        d2 = int(s[2]) if len(s) > 2 and s[1] == "." else 0
        out[idx] = d1 * 10 + d2
    return out


def _build_benford_test(
    kind: str,
    digits_seq: np.ndarray,
    counts: np.ndarray,
    expected_probs: np.ndarray,
    n_valid: int,
    include_all_digits: bool,
) -> dict[str, object]:
    nf = float(n_valid)
    expected_counts = nf * expected_probs
    obs_f = counts.astype(np.float64)
    obs_props = obs_f / nf
    deviations = obs_props - expected_probs
    diff = obs_f - expected_counts

    chi2_stat = float(max(0.0, math.fsum(((diff * diff) / expected_counts).tolist())))
    df = int(counts.shape[0] - 1)
    chi2_pvalue = float(stats.chi2.sf(chi2_stat, df))

    pos_mask = counts > 0
    g_terms = obs_f[pos_mask] * np.log(obs_f[pos_mask] / expected_counts[pos_mask])
    g_stat = float(max(0.0, 2.0 * math.fsum(g_terms.tolist())))
    g_pvalue = float(stats.chi2.sf(g_stat, df))

    mad = float(math.fsum(np.abs(deviations).tolist()) / float(counts.shape[0]))
    conformity = _classify_mad(kind, mad)

    continuity = 0.5 / nf
    abs_dev = np.abs(deviations)
    se = np.sqrt(expected_probs * (1.0 - expected_probs) / nf)
    z_stats = np.where(abs_dev > continuity, (abs_dev - continuity) / se, 0.0)
    z_pvals = special.erfc(z_stats / math.sqrt(2.0))

    digit_rows = [
        {
            "digit": int(digits_seq[i]),
            "observed_count": int(counts[i]),
            "expected_count": float(expected_counts[i]),
            "observed_prop": float(obs_props[i]),
            "expected_prop": float(expected_probs[i]),
            "deviation": float(deviations[i]),
            "z_statistic": float(z_stats[i]),
            "z_pvalue": float(z_pvals[i]),
        }
        for i in range(counts.shape[0])
    ]

    result: dict[str, object] = {
        "n_valid": int(n_valid),
        "degrees_of_freedom": df,
        "chi2_stat": chi2_stat,
        "chi2_pvalue": chi2_pvalue,
        "g_stat": g_stat,
        "g_pvalue": g_pvalue,
        "mad": mad,
        "conformity": conformity,
    }
    if include_all_digits:
        result["digits"] = digit_rows
    else:
        top_z = sorted(digit_rows, key=lambda r: (-r["z_statistic"], r["digit"]))[:5]
        result["top_z_digits"] = top_z
    return result


def analyze_benford_suite(
    values: np.ndarray,
    use_absolute_value: bool = False,
    min_value: float | None = None,
    include_all_digits: bool = True,
) -> dict[str, object]:
    raw = np.asarray(values, dtype=np.float64)
    total_input = int(raw.shape[0])
    finite_mask = np.isfinite(raw)
    excluded_non_finite = int(total_input - np.sum(finite_mask))

    x = np.abs(raw[finite_mask]) if use_absolute_value else raw[finite_mask]
    pos_mask = x > 0.0
    excluded_non_positive = int(x.shape[0] - np.sum(pos_mask))
    x = x[pos_mask]

    if min_value is not None:
        min_mask = x >= min_value
        excluded_below_min = int(x.shape[0] - np.sum(min_mask))
        x = x[min_mask]
    else:
        excluded_below_min = 0

    n_valid = int(x.shape[0])
    if n_valid == 0:
        raise ValueError("No valid positive finite values for Benford analysis")

    l10 = np.log10(x)
    d12 = _extract_d12_vectorized(x, l10)
    d1 = d12 // 10
    d2 = d12 % 10

    counts_d1 = np.bincount(d1 - 1, minlength=9)
    counts_d2 = np.bincount(d2, minlength=10)
    counts_d12 = np.bincount(d12 - 10, minlength=90)

    seq_d1 = np.arange(1, 10, dtype=np.int64)
    seq_d2 = np.arange(0, 10, dtype=np.int64)
    seq_d12 = np.arange(10, 100, dtype=np.int64)

    probs_d1 = np.log10(1.0 + 1.0 / seq_d1.astype(np.float64))
    probs_d12 = np.log10(1.0 + 1.0 / seq_d12.astype(np.float64))
    probs_d2 = np.array(
        [math.fsum(math.log10(1.0 + 1.0 / (10 * k + d)) for k in range(1, 10)) for d in range(10)],
        dtype=np.float64,
    )

    nearest = np.rint(l10)
    mantissa = np.where(np.abs(l10 - nearest) < 1.0e-14, 0.0, l10 - np.floor(l10))
    mantissa = np.where((mantissa >= 0.0) & (mantissa < 1.0), mantissa, 0.0)

    angles = 2.0 * math.pi * mantissa
    mean_cos = float(math.fsum(np.cos(angles).tolist()) / n_valid)
    mean_sin = float(math.fsum(np.sin(angles).tolist()) / n_valid)
    l2_stat = mean_cos * mean_cos + mean_sin * mean_sin
    rayleigh_pvalue = float(min(1.0, max(0.0, math.exp(-n_valid * l2_stat))))
    mean_mantissa = float(np.mean(mantissa))
    variance_mantissa = float(np.var(mantissa, ddof=1)) if n_valid >= 2 else 0.0
    min_val = float(np.min(x))
    max_val = float(np.max(x))
    oom = float(max(0.0, math.log10(max_val) - math.log10(min_val)))

    return {
        "total_input": total_input,
        "used_count": n_valid,
        "excluded_non_finite": excluded_non_finite,
        "excluded_non_positive": excluded_non_positive,
        "excluded_below_min": excluded_below_min,
        "first_digit": _build_benford_test("D1", seq_d1, counts_d1, probs_d1, n_valid, include_all_digits),
        "second_digit": _build_benford_test("D2", seq_d2, counts_d2, probs_d2, n_valid, include_all_digits),
        "first_two_digits": _build_benford_test("D12", seq_d12, counts_d12, probs_d12, n_valid, include_all_digits),
        "mantissa_arc": {
            "n_valid": n_valid,
            "mean_cos": mean_cos,
            "mean_sin": mean_sin,
            "l2_stat": l2_stat,
            "rayleigh_pvalue": rayleigh_pvalue,
            "mean_mantissa": mean_mantissa,
            "variance_mantissa": variance_mantissa,
            "order_of_magnitude": oom,
        },
    }


# ---------------------------------------------------------------------------
# 2. Dual CSR/CSC Graph Representation & Loaders
# ---------------------------------------------------------------------------

@dataclass
class PaymentGraph:
    num_vertices: int
    account_ids: list[str]
    account_to_id: dict[str, int]
    edge_src: np.ndarray
    edge_dst: np.ndarray
    edge_amount: np.ndarray
    edge_ts: np.ndarray
    out_offsets: np.ndarray
    out_targets: np.ndarray
    out_edge_ids: np.ndarray
    in_offsets: np.ndarray
    in_sources: np.ndarray
    in_edge_ids: np.ndarray
    out_weights: np.ndarray
    in_weights: np.ndarray
    num_dangling: int
    num_self_loops: int

    def summary(self) -> dict[str, object]:
        num_edges = int(self.edge_src.shape[0])
        return {
            "num_vertices": int(self.num_vertices),
            "num_edges": num_edges,
            "num_dangling": int(self.num_dangling),
            "num_self_loops": int(self.num_self_loops),
            "total_volume": float(math.fsum(self.edge_amount.tolist())),
            "min_timestamp": int(np.min(self.edge_ts)) if num_edges > 0 else None,
            "max_timestamp": int(np.max(self.edge_ts)) if num_edges > 0 else None,
        }


def _build_csr_csc(
    account_ids: list[str],
    account_to_id: dict[str, int],
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_amount: np.ndarray,
    edge_ts: np.ndarray,
) -> PaymentGraph:
    n = len(account_ids)
    m = int(edge_src.shape[0])
    edge_ids = np.arange(m, dtype=np.int64)

    # Canonical slice order matching docs/MATH_SPEC.md Section 1.3: (timestamp, neighbor, edge_id).
    out_order = np.lexsort((edge_ids, edge_dst, edge_ts, edge_src))
    out_counts = np.bincount(edge_src, minlength=n)
    out_offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(out_counts, out=out_offsets[1:])
    out_targets = edge_dst[out_order]
    out_edge_ids = edge_ids[out_order]

    in_order = np.lexsort((edge_ids, edge_src, edge_ts, edge_dst))
    in_counts = np.bincount(edge_dst, minlength=n)
    in_offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(in_counts, out=in_offsets[1:])
    in_sources = edge_src[in_order]
    in_edge_ids = edge_ids[in_order]

    out_weights = np.bincount(edge_src, weights=edge_amount, minlength=n).astype(np.float64)
    in_weights = np.bincount(edge_dst, weights=edge_amount, minlength=n).astype(np.float64)

    return PaymentGraph(
        num_vertices=n,
        account_ids=account_ids,
        account_to_id=account_to_id,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_amount=edge_amount,
        edge_ts=edge_ts,
        out_offsets=out_offsets,
        out_targets=out_targets,
        out_edge_ids=out_edge_ids,
        in_offsets=in_offsets,
        in_sources=in_sources,
        in_edge_ids=in_edge_ids,
        out_weights=out_weights,
        in_weights=in_weights,
        num_dangling=int(np.sum(out_counts == 0)),
        num_self_loops=int(np.sum(edge_src == edge_dst)),
    )


def load_transaction_graph_csv(
    path: Path,
    src_col: str = "src",
    dst_col: str = "dst",
    amount_col: str = "amount",
    ts_col: str = "timestamp",
) -> tuple[PaymentGraph, np.ndarray]:
    df = pd.read_csv(
        path,
        usecols=[src_col, dst_col, amount_col, ts_col],
        dtype={src_col: str, dst_col: str, amount_col: np.float64, ts_col: np.int64},
    )
    src_vals = df[src_col].to_numpy()
    dst_vals = df[dst_col].to_numpy()
    amt_vals = df[amount_col].to_numpy(dtype=np.float64)
    ts_vals = df[ts_col].to_numpy(dtype=np.int64)

    # Preserve exact Rust intern order: per row, intern src then dst.
    m = len(df)
    interleaved = np.empty(2 * m, dtype=object)
    interleaved[0::2] = src_vals
    interleaved[1::2] = dst_vals
    codes, uniques = pd.factorize(interleaved, sort=False)
    account_ids = [str(u) for u in uniques.tolist()]
    account_to_id = {acct: i for i, acct in enumerate(account_ids)}
    edge_src = codes[0::2].astype(np.int64, copy=False)
    edge_dst = codes[1::2].astype(np.int64, copy=False)

    graph = _build_csr_csc(account_ids, account_to_id, edge_src, edge_dst, amt_vals, ts_vals)
    return graph, amt_vals


def _parse_date_to_unix_sec(raw: str, fallback: int) -> int:
    s = raw.strip()
    if not s:
        return fallback
    if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
        return int(s)
    if "-" in s:
        part = s.split("T", 1)[0].split(" ", 1)[0]
        y, m, d = (int(x) for x in part.split("-"))
        return int(dt.datetime(y, m, d, tzinfo=dt.UTC).timestamp())
    if "/" in s:
        part = s.split("T", 1)[0].split(" ", 1)[0]
        m, d, y = (int(x) for x in part.split("/"))
        return int(dt.datetime(y, m, d, tzinfo=dt.UTC).timestamp())
    raise ValueError(f"Cannot parse timestamp/date: {raw!r}")


def load_cms_open_payments_csv(path: Path) -> tuple[PaymentGraph, np.ndarray]:
    """Mirror crates/amlgraph-core/src/io.rs::read_cms_open_payments_csv exactly."""
    amounts: list[float] = []
    src_ids: list[int] = []
    dst_ids: list[int] = []
    edge_amounts: list[float] = []
    edge_ts: list[int] = []
    account_ids: list[str] = []
    account_to_id: dict[str, int] = {}

    def intern(label: str) -> int:
        idx = account_to_id.get(label)
        if idx is None:
            idx = len(account_ids)
            account_ids.append(label)
            account_to_id[label] = idx
        return idx

    seq_tick = 0
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for line_num, row in enumerate(reader, start=2):
            amt_raw = (row.get("amount_usd") or "").strip()
            if not amt_raw:
                continue
            amount = float(amt_raw)
            if not math.isfinite(amount) or amount <= 0.0:
                continue
            amounts.append(amount)

            mfg = (row.get("manufacturer_id") or "").strip()
            if not mfg:
                continue
            src_label = f"mfg_{mfg}"

            prof = (row.get("covered_recipient_profile_id") or "").strip()
            hosp = (row.get("teaching_hospital_id") or "").strip()
            ent = (row.get("noncovered_recipient_entity_name") or "").strip()
            rec_fb = (row.get("record_id") or "").strip()

            if prof:
                dst_label = f"prof_{prof}"
            elif hosp:
                dst_label = f"hosp_{hosp}"
            elif ent:
                dst_label = f"ent_{ent}"
            elif rec_fb:
                dst_label = f"rec_{rec_fb}"
            else:
                dst_label = f"row_{line_num}"

            ts = _parse_date_to_unix_sec(row.get("date_of_payment") or "", seq_tick)
            seq_tick += 1

            src_ids.append(intern(src_label))
            dst_ids.append(intern(dst_label))
            edge_amounts.append(amount)
            edge_ts.append(ts)

    amt_arr = np.array(amounts, dtype=np.float64)
    graph = _build_csr_csc(
        account_ids,
        account_to_id,
        np.array(src_ids, dtype=np.int64),
        np.array(dst_ids, dtype=np.int64),
        np.array(edge_amounts, dtype=np.float64),
        np.array(edge_ts, dtype=np.int64),
    )
    return graph, amt_arr


def parse_seeds(graph: PaymentGraph, raw: str) -> list[tuple[int, float]]:
    seeds: list[tuple[int, float]] = []
    for item in raw.split(","):
        s = item.strip()
        if not s:
            continue
        if ":" in s:
            acct, w_str = s.split(":", 1)
            acct = acct.strip()
            weight = float(w_str.strip())
        else:
            acct, weight = s, 1.0
        if acct not in graph.account_to_id:
            raise ValueError(f"Seed account not found in graph: {acct}")
        seeds.append((graph.account_to_id[acct], weight))
    return seeds


# ---------------------------------------------------------------------------
# 3. Exact O(V+E) Fan-In & Fan-Out Structuring Detector
# ---------------------------------------------------------------------------

def _is_better_peak(
    cand: tuple[float, int, int, int, int],
    best: tuple[float, int, int, int, int],
) -> bool:
    # (total_amount desc, tx_count desc, distinct_cp desc, span asc, start_ts asc)
    c_tot, c_tx, c_cp, c_span, c_start = cand
    b_tot, b_tx, b_cp, b_span, b_start = best
    if c_tot != b_tot:
        return c_tot > b_tot
    if c_tx != b_tx:
        return c_tx > b_tx
    if c_cp != b_cp:
        return c_cp > b_cp
    if c_span != b_span:
        return c_span < b_span
    return c_start < b_start


def detect_structuring(
    graph: PaymentGraph,
    ctr_threshold: float = 10_000.0,
    min_amount: float = 8_000.0,
    max_amount: float = 10_000.0,
    window_seconds: int = 86_400,
    min_tx_count: int = 3,
    min_distinct_cp: int = 2,
    min_aggregate_amount: float = 10_000.0,
) -> tuple[dict[str, object], np.ndarray, np.ndarray, np.ndarray]:
    n = graph.num_vertices
    amounts = graph.edge_amount
    timestamps = graph.edge_ts
    band_width = max_amount - min_amount

    # Vectorized pre-filter: mark band edges once in O(E).
    band_mask = (amounts >= min_amount) & (amounts < max_amount)
    total_band_edges = int(np.sum(band_mask))

    fan_in_counts = np.zeros(n, dtype=np.int64)
    fan_out_counts = np.zeros(n, dtype=np.int64)
    max_intensity = np.zeros(n, dtype=np.float64)

    def sweep(
        offsets: np.ndarray,
        edge_ids: np.ndarray,
        cps: np.ndarray,
        counts_out: np.ndarray,
    ) -> list[dict[str, object]]:
        alerts: list[dict[str, object]] = []
        # Find candidate vertices with >= min_tx_count band edges using vectorized bincount.
        band_flags = band_mask[edge_ids]
        v_ids = np.repeat(np.arange(n, dtype=np.int64), np.diff(offsets))
        cand_counts = np.bincount(v_ids[band_flags], minlength=n)
        candidates = np.flatnonzero(cand_counts >= min_tx_count)

        for v_np in candidates:
            v = int(v_np)
            s = int(offsets[v])
            e = int(offsets[v + 1])
            slice_eids = edge_ids[s:e]
            slice_mask = band_mask[slice_eids]
            b_eids = slice_eids[slice_mask]
            b_cps = cps[s:e][slice_mask]
            b_amts = amounts[b_eids]
            b_ts = timestamps[b_eids]

            left = 0
            cp_counts: dict[int, int] = {}
            win_sum = 0.0
            best_key: tuple[float, int, int, int, int] | None = None
            best_lr: tuple[int, int] = (0, 0)
            union_count = 0
            active_union: tuple[int, int] | None = None

            b_len = int(b_eids.shape[0])
            b_ts_list = b_ts.tolist()
            b_amts_list = b_amts.tolist()
            b_cps_list = b_cps.tolist()

            for right in range(b_len):
                cp_r = b_cps_list[right]
                cp_counts[cp_r] = cp_counts.get(cp_r, 0) + 1
                win_sum += b_amts_list[right]
                ts_r = b_ts_list[right]

                while ts_r - b_ts_list[left] > window_seconds:
                    cp_l = b_cps_list[left]
                    new_c = cp_counts[cp_l] - 1
                    if new_c == 0:
                        del cp_counts[cp_l]
                    else:
                        cp_counts[cp_l] = new_c
                    win_sum -= b_amts_list[left]
                    left += 1

                tx_cnt = right - left + 1
                dist_cp = len(cp_counts)
                if tx_cnt < min_tx_count or dist_cp < min_distinct_cp:
                    continue

                # Exact compensated check near boundary to avoid floating-point drift.
                if win_sum < min_aggregate_amount * (1.0 - 1.0e-12):
                    continue
                exact_sum = math.fsum(b_amts_list[left : right + 1])
                if exact_sum < min_aggregate_amount:
                    continue

                if active_union is not None and left <= active_union[1] + 1:
                    active_union = (active_union[0], max(active_union[1], right))
                else:
                    if active_union is not None:
                        union_count += active_union[1] - active_union[0] + 1
                    active_union = (left, right)

                start_ts = b_ts_list[left]
                cand = (exact_sum, tx_cnt, dist_cp, ts_r - start_ts, start_ts)
                if best_key is None or _is_better_peak(cand, best_key):
                    best_key = cand
                    best_lr = (left, right)

            if active_union is not None:
                union_count += active_union[1] - active_union[0] + 1

            if best_key is not None:
                l_idx, r_idx = best_lr
                win_amts = b_amts_list[l_idx : r_idx + 1]
                total_amt = math.fsum(win_amts)
                c = float(r_idx - l_idx + 1)
                k = float(best_key[2])
                mean_amt = total_amt / c
                mean_prox = math.fsum((a - min_amount) / band_width for a in win_amts) / c
                intensity = (total_amt / ctr_threshold) * (0.5 + 0.5 * mean_prox) * (k / c)

                counts_out[v] = union_count
                max_intensity[v] = max(max_intensity[v], intensity)

                alerts.append(
                    {
                        "account": graph.account_ids[v],
                        "vertex": v,
                        "tx_count": int(r_idx - l_idx + 1),
                        "distinct_counterparties": int(best_key[2]),
                        "total_amount": float(total_amt),
                        "mean_amount": float(mean_amt),
                        "intensity_score": float(intensity),
                        "total_qualifying_edges": int(union_count),
                        "window_start": int(b_ts_list[l_idx]),
                        "window_end": int(b_ts_list[r_idx]),
                    }
                )

        alerts.sort(key=lambda a: (-a["intensity_score"], a["vertex"]))
        return alerts

    fan_in_alerts = sweep(graph.in_offsets, graph.in_edge_ids, graph.in_sources, fan_in_counts)
    fan_out_alerts = sweep(graph.out_offsets, graph.out_edge_ids, graph.out_targets, fan_out_counts)

    report: dict[str, object] = {
        "total_band_edges_scanned": total_band_edges,
        "fan_in_count": len(fan_in_alerts),
        "fan_out_count": len(fan_out_alerts),
        "fan_in_alerts": fan_in_alerts,
        "fan_out_alerts": fan_out_alerts,
    }
    return report, fan_in_counts, fan_out_counts, max_intensity


# ---------------------------------------------------------------------------
# 4. Bounded-Length Cycles & Temporal Layering Chains
# ---------------------------------------------------------------------------

def detect_topological_cycles_algebraic(
    graph: PaymentGraph,
    min_length: int = 2,
    max_length: int = 4,
) -> tuple[dict[str, object], np.ndarray]:
    """Exact vectorized scipy.sparse cycle counts & per-vertex participation for L <= 4.

    Uses exact closed-walk inclusion-exclusion on binary loopless adjacency A (int64):
      C_2 = tr(A^2) / 2
      C_3 = tr(A^3) / 3
      C_4 = (tr(A^4) - 2 * sum_u b_u^2 + tr(A^2)) / 4, where b_u = (A^2)_{uu}.
    """
    if min_length < 2 or max_length > 4 or max_length < min_length:
        raise ValueError("Algebraic cycle counter supports 2 <= min_length <= max_length <= 4")

    n = graph.num_vertices
    mask = graph.edge_src != graph.edge_dst
    src = graph.edge_src[mask]
    dst = graph.edge_dst[mask]

    if src.size == 0:
        counts = [{"length": L, "count": 0} for L in range(min_length, max_length + 1)]
        return (
            {"total_cycles": 0, "truncated": False, "count_by_length": counts},
            np.zeros(n, dtype=np.int64),
        )

    # Deduplicate parallel arcs into binary simple digraph matrix A.
    pairs = src * n + dst if n <= 1_000_000 else np.vstack([src, dst]).T
    if n <= 1_000_000:
        uniq = np.unique(pairs)
        u_src = uniq // n
        u_dst = uniq % n
    else:
        uniq = np.unique(pairs, axis=0)
        u_src = uniq[:, 0]
        u_dst = uniq[:, 1]

    data = np.ones(u_src.shape[0], dtype=np.int64)
    A = sparse.csr_matrix((data, (u_src, u_dst)), shape=(n, n), dtype=np.int64)
    AT = A.T.tocsr()
    B = (A @ A).tocsr()

    b = B.diagonal().astype(np.int64)
    tr_a2 = int(np.sum(b))
    c2 = tr_a2 // 2

    part = np.zeros(n, dtype=np.int64)
    count_by_length: list[tuple[int, int]] = []

    if min_length <= 2 <= max_length:
        count_by_length.append((2, c2))
        part += b

    if max_length >= 3:
        c3_v = np.asarray(B.multiply(AT).sum(axis=1), dtype=np.int64).ravel()
        c3 = int(np.sum(c3_v)) // 3
        if min_length <= 3 <= max_length:
            count_by_length.append((3, c3))
            part += c3_v

    if max_length >= 4:
        tr_a4_v = np.asarray(B.multiply(B.T).sum(axis=1), dtype=np.int64).ravel()
        mutual = A.multiply(AT).tocsr()
        non_simple_2 = mutual @ (b - 1)
        c4_v = tr_a4_v - (b * b) - non_simple_2
        c4 = int(np.sum(c4_v)) // 4
        if min_length <= 4 <= max_length:
            count_by_length.append((4, c4))
            part += c4_v

    total = sum(cnt for _, cnt in count_by_length)
    report: dict[str, object] = {
        "total_cycles": int(total),
        "truncated": False,
        "count_by_length": [{"length": L, "count": int(cnt)} for L, cnt in count_by_length],
    }
    return report, part


def detect_temporal_cycles(
    graph: PaymentGraph,
    min_length: int = 2,
    max_length: int = 4,
    max_window_seconds: int | None = 86_400,
    min_amount: float = 1_000.0,
    min_retention_ratio: float = 0.80,
    max_retention_ratio: float = 1.05,
    max_cycles: int | None = None,
) -> dict[str, object]:
    m = int(graph.edge_src.shape[0])
    out_offsets = graph.out_offsets.tolist()
    out_eids = graph.out_edge_ids.tolist()
    out_dsts = graph.out_targets.tolist()
    amounts = graph.edge_amount.tolist()
    timestamps = graph.edge_ts.tolist()
    edge_src = graph.edge_src.tolist()
    edge_dst = graph.edge_dst.tolist()

    # Pre-slice timestamp lists per active vertex for fast bisect calls.
    out_ts_by_v = [
        [timestamps[eid] for eid in out_eids[out_offsets[v] : out_offsets[v + 1]]]
        for v in range(graph.num_vertices)
    ]

    counts = {L: 0 for L in range(min_length, max_length + 1)}
    total = 0
    truncated = False
    on_path = [False] * graph.num_vertices
    path_edges: list[int] = []

    def dfs(root: int, e0: int, t0: int, max_ts: int | None, u: int, t_prev: int, w_prev: float) -> None:
        nonlocal total, truncated
        if truncated:
            return
        depth = len(path_edges)
        s = out_offsets[u]
        e = out_offsets[u + 1]
        if s == e:
            return
        ts_list = out_ts_by_v[u]
        lo = bisect.bisect_left(ts_list, t_prev)
        hi = bisect.bisect_right(ts_list, max_ts) if max_ts is not None else len(ts_list)

        min_w = w_prev * (min_retention_ratio * (1.0 - 1.0e-12))
        max_w = w_prev * (max_retention_ratio * (1.0 + 1.0e-12))

        for off in range(lo, hi):
            idx = s + off
            eid = out_eids[idx]
            w_node = out_dsts[idx]
            amt = amounts[eid]
            if amt < min_amount or amt < min_w or amt > max_w:
                continue
            ratio = amt / w_prev
            if ratio < min_retention_ratio or ratio > max_retention_ratio:
                continue
            ts = timestamps[eid]

            if w_node == root:
                cyc_len = depth + 1
                if min_length <= cyc_len <= max_length:
                    if ts == t0:
                        wrap_ratio = amounts[e0] / amt
                        if (
                            min_retention_ratio <= wrap_ratio <= max_retention_ratio
                            and (eid < e0 or any(pe < e0 for pe in path_edges[1:]))
                        ):
                            continue
                    if max_cycles is not None and total >= max_cycles:
                        truncated = True
                        return
                    counts[cyc_len] += 1
                    total += 1
            elif depth + 1 < max_length and not on_path[w_node]:
                on_path[w_node] = True
                path_edges.append(eid)
                dfs(root, e0, t0, max_ts, w_node, ts, amt)
                path_edges.pop()
                on_path[w_node] = False
                if truncated:
                    return

    for e0 in range(m):
        if truncated:
            break
        w0 = amounts[e0]
        if w0 < min_amount:
            continue
        v0 = edge_src[e0]
        v1 = edge_dst[e0]
        if v0 == v1:
            continue
        t0 = timestamps[e0]
        max_ts = t0 + max_window_seconds if max_window_seconds is not None else None
        path_edges.append(e0)
        on_path[v1] = True
        dfs(v0, e0, t0, max_ts, v1, t0, w0)
        on_path[v1] = False
        path_edges.pop()

    return {
        "total_cycles": int(total),
        "truncated": truncated,
        "count_by_length": [{"length": L, "count": int(counts[L])} for L in range(min_length, max_length + 1)],
    }


def detect_layering_chains(
    graph: PaymentGraph,
    min_hops: int = 3,
    max_hops: int = 6,
    min_initial_amount: float = 10_000.0,
    max_hop_delay_seconds: int = 86_400,
    max_total_duration_seconds: int = 604_800,
    min_hop_retention: float = 0.85,
    max_hop_retention: float = 1.02,
    min_cum_retention: float = 0.50,
    max_cum_retention: float = 1.10,
    max_chains: int | None = None,
) -> tuple[dict[str, object], np.ndarray]:
    n = graph.num_vertices
    m = int(graph.edge_src.shape[0])
    out_offsets = graph.out_offsets.tolist()
    out_eids = graph.out_edge_ids.tolist()
    out_dsts = graph.out_targets.tolist()
    amounts = graph.edge_amount.tolist()
    timestamps = graph.edge_ts.tolist()
    edge_src = graph.edge_src.tolist()
    edge_dst = graph.edge_dst.tolist()

    # Pre-filter timestamp slices only for vertices that have outgoing edges.
    out_ts_by_v = [
        [timestamps[eid] for eid in out_eids[out_offsets[v] : out_offsets[v + 1]]]
        for v in range(n)
    ]

    counts = {h: 0 for h in range(min_hops, max_hops + 1)}
    part = np.zeros(n, dtype=np.int64)
    total = 0
    truncated = False
    on_path = [False] * n
    path_vertices: list[int] = []

    def dfs(u: int, t0: int, t_prev: int, w0: float, w_prev: float, hops: int) -> None:
        nonlocal total, truncated
        if truncated:
            return
        if hops >= min_hops:
            cum_ret = w_prev / w0
            if min_cum_retention <= cum_ret <= max_cum_retention:
                if max_chains is not None and total >= max_chains:
                    truncated = True
                    return
                counts[hops] += 1
                total += 1
                for pv in path_vertices:
                    part[pv] += 1

        if hops >= max_hops:
            return

        max_t = min(t_prev + max_hop_delay_seconds, t0 + max_total_duration_seconds)
        s = out_offsets[u]
        e = out_offsets[u + 1]
        if s == e:
            return
        ts_list = out_ts_by_v[u]
        lo = bisect.bisect_left(ts_list, t_prev)
        hi = bisect.bisect_right(ts_list, max_t)

        min_w = w_prev * (min_hop_retention * (1.0 - 1.0e-12))
        max_w = w_prev * (max_hop_retention * (1.0 + 1.0e-12))

        for off in range(lo, hi):
            idx = s + off
            w_node = out_dsts[idx]
            if on_path[w_node]:
                continue
            eid = out_eids[idx]
            amt = amounts[eid]
            if amt < min_w or amt > max_w:
                continue
            hop_ret = amt / w_prev
            if hop_ret < min_hop_retention or hop_ret > max_hop_retention:
                continue
            on_path[w_node] = True
            path_vertices.append(w_node)
            dfs(w_node, t0, timestamps[eid], w0, amt, hops + 1)
            path_vertices.pop()
            on_path[w_node] = False
            if truncated:
                return

    for e0 in range(m):
        if truncated:
            break
        w0 = amounts[e0]
        if w0 < min_initial_amount:
            continue
        v0 = edge_src[e0]
        v1 = edge_dst[e0]
        if v0 == v1:
            continue
        t0 = timestamps[e0]
        path_vertices.append(v0)
        path_vertices.append(v1)
        on_path[v0] = True
        on_path[v1] = True
        dfs(v1, t0, t0, w0, w0, 1)
        on_path[v0] = False
        on_path[v1] = False
        path_vertices.clear()

    report: dict[str, object] = {
        "total_chains": int(total),
        "truncated": truncated,
        "count_by_hops": [{"hops": h, "count": int(counts[h])} for h in range(min_hops, max_hops + 1)],
    }
    return report, part


# ---------------------------------------------------------------------------
# 5. Sparse Power-Iteration PageRank & PPR (scipy.sparse)
# ---------------------------------------------------------------------------

def build_transition_matrix_T(graph: PaymentGraph) -> tuple[sparse.csr_matrix, np.ndarray]:
    n = graph.num_vertices
    if graph.edge_src.shape[0] == 0:
        empty = sparse.csr_matrix((n, n), dtype=np.float64)
        return empty, np.arange(n, dtype=np.int64)

    # Collapse parallel edges by summing amounts into CSR, then row-normalize.
    W = sparse.csr_matrix(
        (graph.edge_amount, (graph.edge_src, graph.edge_dst)),
        shape=(n, n),
        dtype=np.float64,
    )
    W.sum_duplicates()
    row_sums = np.asarray(W.sum(axis=1)).ravel()
    dangling = np.flatnonzero(row_sums == 0.0)
    inv_row = np.zeros(n, dtype=np.float64)
    pos = row_sums > 0.0
    inv_row[pos] = 1.0 / row_sums[pos]
    P = sparse.diags(inv_row) @ W
    return P.T.tocsr(), dangling


def solve_pagerank(
    P_T: sparse.csr_matrix,
    dangling: np.ndarray,
    num_vertices: int,
    personalization: np.ndarray | None = None,
    damping: float = 0.85,
    tol: float = 1.0e-12,
    max_iter: int = 500,
    dangling_policy: str = "personalization",
) -> dict[str, object]:
    n = num_vertices
    if personalization is None:
        v = np.full(n, 1.0 / n, dtype=np.float64)
        d = v
    else:
        v = personalization.astype(np.float64, copy=True)
        v /= v.sum()
        d = v if dangling_policy == "personalization" else np.full(n, 1.0 / n, dtype=np.float64)

    r_curr = v.copy()
    one_minus_alpha = 1.0 - damping
    iterations = 0
    residual_l1 = float("inf")
    converged = False
    dangling_mass = float(r_curr[dangling].sum()) if dangling.size > 0 else 0.0

    for it in range(1, max_iter + 1):
        iterations = it
        r_next = damping * (P_T @ r_curr) + (damping * dangling_mass) * d + one_minus_alpha * v
        r_sum = float(r_next.sum())
        if r_sum > 0.0:
            r_next /= r_sum
        residual_l1 = float(np.abs(r_next - r_curr).sum())
        dangling_mass = float(r_next[dangling].sum()) if dangling.size > 0 else 0.0
        r_curr = r_next
        if residual_l1 <= tol:
            converged = True
            break

    return {
        "scores": r_curr,
        "iterations": iterations,
        "converged": converged,
        "residual_l1": residual_l1,
        "error_bound_l1": (damping / one_minus_alpha) * residual_l1,
        "dangling_mass": dangling_mass,
        "sum_scores": float(r_curr.sum()),
    }


def format_pagerank_result(
    graph: PaymentGraph,
    res: dict[str, object],
    top: int,
    include_full_scores: bool,
) -> dict[str, object]:
    scores: np.ndarray = res["scores"]  # type: ignore[assignment]
    order = np.lexsort((np.arange(graph.num_vertices), -scores))
    top_idx = order[:top]
    out: dict[str, object] = {
        "num_vertices": int(graph.num_vertices),
        "num_edges": int(graph.edge_src.shape[0]),
        "iterations": int(res["iterations"]),
        "converged": bool(res["converged"]),
        "residual_l1": float(res["residual_l1"]),
        "error_bound_l1": float(res["error_bound_l1"]),
        "dangling_mass": float(res["dangling_mass"]),
        "sum_scores": float(res["sum_scores"]),
        "top_accounts": [
            {
                "account": graph.account_ids[int(i)],
                "vertex": int(i),
                "score": float(scores[int(i)]),
            }
            for i in top_idx
        ],
    }
    if include_full_scores:
        out["scores"] = scores.tolist()
    return out


# ---------------------------------------------------------------------------
# 6. Integrated 16-Feature Account Matrix + sklearn IsolationForest
# ---------------------------------------------------------------------------

def build_aml_features(
    graph: PaymentGraph,
    fi_counts: np.ndarray,
    fo_counts: np.ndarray,
    max_intensity: np.ndarray,
    cycle_part: np.ndarray,
    layering_part: np.ndarray,
    pr_scores: np.ndarray,
    ppr_scores: np.ndarray,
) -> np.ndarray:
    n = graph.num_vertices
    d_out = np.diff(graph.out_offsets).astype(np.float64)
    d_in = np.diff(graph.in_offsets).astype(np.float64)
    d_tot = d_out + d_in
    s_out = graph.out_weights
    s_in = graph.in_weights

    # Vectorized unique counterparty count per vertex via undirected unique edges.
    e_src = graph.edge_src
    e_dst = graph.edge_dst
    u_pair_a = np.concatenate([e_src, e_dst])
    u_pair_b = np.concatenate([e_dst, e_src])
    if n <= 1_000_000:
        uniq = np.unique(u_pair_a * n + u_pair_b)
        distinct_cp = np.bincount(uniq // n, minlength=n).astype(np.float64)
    else:
        uniq = np.unique(np.vstack([u_pair_a, u_pair_b]).T, axis=0)
        distinct_cp = np.bincount(uniq[:, 0], minlength=n).astype(np.float64)

    mean_out = np.where(d_out > 0, s_out / np.maximum(d_out, 1.0), 0.0)
    mean_in = np.where(d_in > 0, s_in / np.maximum(d_in, 1.0), 0.0)

    # Unbiased sample std of outgoing transaction amounts per vertex.
    diff_sq = (graph.edge_amount - mean_out[e_src]) ** 2
    sum_sq = np.bincount(e_src, weights=diff_sq, minlength=n)
    std_out = np.where(d_out >= 2, np.sqrt(np.maximum(0.0, sum_sq / np.maximum(d_out - 1.0, 1.0))), 0.0)

    X = np.empty((n, 16), dtype=np.float64)
    X[:, 0] = np.log1p(d_out)
    X[:, 1] = np.log1p(d_in)
    X[:, 2] = np.log1p(s_out)
    X[:, 3] = np.log1p(s_in)
    X[:, 4] = (s_out - s_in) / (s_out + s_in + 1.0e-12)
    X[:, 5] = distinct_cp / np.maximum(1.0, d_tot)
    X[:, 6] = np.log1p(mean_out)
    X[:, 7] = np.log1p(std_out)
    X[:, 8] = np.log1p(mean_in)
    X[:, 9] = fi_counts.astype(np.float64)
    X[:, 10] = fo_counts.astype(np.float64)
    X[:, 11] = max_intensity
    X[:, 12] = np.log1p(cycle_part.astype(np.float64))
    X[:, 13] = np.log1p(layering_part.astype(np.float64))
    X[:, 14] = np.log10(1.0e-15 + pr_scores)
    X[:, 15] = np.log10(1.0e-15 + ppr_scores)
    return X


def run_iforest(
    X: np.ndarray,
    num_trees: int = 200,
    subsample_size: int = 256,
    seed: int = 42,
    score_threshold: float = 0.60,
    top: int = 20,
    include_full_scores: bool = False,
    account_ids: list[str] | None = None,
) -> tuple[dict[str, object], float, float]:
    n_rows = int(X.shape[0])
    psi = min(subsample_size, n_rows)
    c_psi = bst_c(psi)

    t_fit = time.perf_counter()
    clf = IsolationForest(
        n_estimators=num_trees,
        max_samples=psi,
        contamination="auto",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X)
    fit_ms = ms_since(t_fit)

    t_score = time.perf_counter()
    # sklearn's score_samples returns -2^(-E[h]/c(psi)), so negation matches Liu-Ting-Zhou Eq. 2.
    scores = -clf.score_samples(X)
    score_ms = ms_since(t_score)

    flagged = scores >= score_threshold
    order = np.lexsort((np.arange(n_rows), -scores))
    top_anoms = []
    for i in order[:top]:
        idx = int(i)
        entry: dict[str, object] = {}
        if account_ids is not None:
            entry["account"] = account_ids[idx]
        entry["row"] = idx
        entry["score"] = float(scores[idx])
        top_anoms.append(entry)

    out: dict[str, object] = {
        "num_rows": n_rows,
        "num_trees": int(num_trees),
        "effective_subsample_size": int(psi),
        "seed": int(seed),
        "c_psi": float(c_psi),
        "threshold_used": float(score_threshold),
        "flagged_count": int(np.sum(flagged)),
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores, ddof=1)) if n_rows >= 2 else 0.0,
        "min_score": float(np.min(scores)),
        "max_score": float(np.max(scores)),
        "top_anomalies": top_anoms,
    }
    if include_full_scores:
        out["scores"] = scores.tolist()
    return out, fit_ms, score_ms


# ---------------------------------------------------------------------------
# Suite Runners
# ---------------------------------------------------------------------------

def _timing_stats(samples: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "mean_ms": float(np.mean(arr)),
    }


def run_graph_suite(
    graph: PaymentGraph,
    amounts: np.ndarray,
    ppr_seed_spec: str | None,
    run_temporal_cycles: bool,
    max_chains: int | None,
    num_trees: int,
    iforest_seed: int,
    include_full: bool,
    top: int = 20,
) -> tuple[dict[str, object], dict[str, float]]:
    t_total = time.perf_counter()

    t0 = time.perf_counter()
    benford = analyze_benford_suite(amounts, include_all_digits=include_full)
    benford_ms = ms_since(t0)

    t1 = time.perf_counter()
    structuring, fi_counts, fo_counts, max_intensity = detect_structuring(graph)
    structuring_ms = ms_since(t1)

    t2 = time.perf_counter()
    topo_cycles, cycle_part = detect_topological_cycles_algebraic(graph, min_length=2, max_length=4)
    temp_cycles = (
        detect_temporal_cycles(
            graph,
            min_length=2,
            max_length=4,
            max_window_seconds=86_400,
            min_amount=1_000.0,
        )
        if run_temporal_cycles
        else None
    )
    layering, layering_part = detect_layering_chains(graph, min_hops=3, max_hops=6, max_chains=max_chains)
    motifs_ms = ms_since(t2)

    t3 = time.perf_counter()
    P_T, dangling = build_transition_matrix_T(graph)
    pr = solve_pagerank(P_T, dangling, graph.num_vertices)
    pagerank_ms = ms_since(t3)

    if ppr_seed_spec:
        seed_pairs = parse_seeds(graph, ppr_seed_spec)
    else:
        seed_pairs = [(0, 1.0)]
    v_seed = np.zeros(graph.num_vertices, dtype=np.float64)
    for vid, w in seed_pairs:
        v_seed[vid] += w

    t4 = time.perf_counter()
    ppr = solve_pagerank(P_T, dangling, graph.num_vertices, personalization=v_seed)
    ppr_ms = ms_since(t4)

    t5 = time.perf_counter()
    X = build_aml_features(
        graph,
        fi_counts,
        fo_counts,
        max_intensity,
        cycle_part,
        layering_part,
        pr["scores"],  # type: ignore[arg-type]
        ppr["scores"],  # type: ignore[arg-type]
    )
    features_ms = ms_since(t5)

    iforest_out, if_fit_ms, if_score_ms = run_iforest(
        X,
        num_trees=num_trees,
        subsample_size=256,
        seed=iforest_seed,
        score_threshold=0.60,
        top=top,
        include_full_scores=include_full,
        account_ids=graph.account_ids,
    )
    total_ms = ms_since(t_total)

    payload: dict[str, object] = {
        "graph_summary": graph.summary(),
        "benford": benford,
        "structuring": structuring,
        "motifs": {
            "topological_cycles": topo_cycles,
            "temporal_cycles": temp_cycles,
            "layering_chains": layering,
        },
        "pagerank": format_pagerank_result(graph, pr, top=top, include_full_scores=include_full),
        "ppr": {
            "seed_accounts": [
                {"account": graph.account_ids[vid], "vertex": vid, "weight": float(w)}
                for vid, w in seed_pairs
            ],
            "result": format_pagerank_result(graph, ppr, top=top, include_full_scores=include_full),
        },
        "iforest": iforest_out,
    }
    if include_full:
        payload["account_ids"] = graph.account_ids
    else:
        # Trim alerts list on scale runs to keep JSON compact.
        struct_dict = payload["structuring"]
        assert isinstance(struct_dict, dict)
        struct_dict["top_fan_in"] = struct_dict["fan_in_alerts"][:top]  # type: ignore[index]
        struct_dict["top_fan_out"] = struct_dict["fan_out_alerts"][:top]  # type: ignore[index]

    timings = {
        "benford_ms": benford_ms,
        "structuring_ms": structuring_ms,
        "motifs_ms": motifs_ms,
        "pagerank_ms": pagerank_ms,
        "ppr_ms": ppr_ms,
        "features_ms": features_ms,
        "iforest_fit_ms": if_fit_ms,
        "iforest_score_ms": if_score_ms,
        "total_compute_ms": total_ms,
    }
    return payload, timings


def benchmark_graph_dataset(
    name: str,
    path: Path,
    mode: str,
    runs: int,
    ppr_seed_spec: str | None,
    run_temporal_cycles: bool,
    max_chains: int | None,
    num_trees: int,
    include_full: bool,
) -> dict[str, object]:
    t_cold = time.perf_counter()
    t_load = time.perf_counter()
    if mode == "cms_open_payments":
        graph, amounts = load_cms_open_payments_csv(path)
    else:
        graph, amounts = load_transaction_graph_csv(path)
    load_ms = ms_since(t_load)

    stage_history: dict[str, list[float]] = defaultdict(list)
    last_payload: dict[str, object] = {}
    cold_compute_ms = 0.0
    cold_total_ms = 0.0

    for r in range(runs):
        payload, timings = run_graph_suite(
            graph=graph,
            amounts=amounts,
            ppr_seed_spec=ppr_seed_spec,
            run_temporal_cycles=run_temporal_cycles,
            max_chains=max_chains,
            num_trees=num_trees,
            iforest_seed=42,
            include_full=include_full,
        )
        if r == 0:
            cold_compute_ms = timings["total_compute_ms"]
            cold_total_ms = ms_since(t_cold)
        for k, v in timings.items():
            stage_history[k].append(v)
        last_payload = payload

    median_ms = float(np.median(stage_history["total_compute_ms"]))
    edges = int(graph.edge_src.shape[0])

    return {
        "name": name,
        "input": str(path),
        "dataset_mode": mode,
        "runs": runs,
        "cold_total_ms": cold_total_ms,
        "cold_load_ms": load_ms,
        "cold_compute_ms": cold_compute_ms,
        "median_ms": median_ms,
        "compute_runs_ms": stage_history["total_compute_ms"],
        "edges_per_sec": (edges / (median_ms / 1_000.0)) if median_ms > 0 else 0.0,
        "peak_rss_mb": peak_rss_mb(),
        "stage_timings": {k.replace("_ms", ""): _timing_stats(v) for k, v in stage_history.items()},
        "results": last_payload,
    }


def benchmark_fdic_dataset(path: Path, runs: int, num_trees: int) -> dict[str, object]:
    t_cold = time.perf_counter()
    t_load = time.perf_counter()
    df = pd.read_csv(path)
    amounts = df["total_assets"].dropna().to_numpy(dtype=np.float64)
    present_cols = [c for c in FDIC_FEATURE_COLS if c in df.columns]
    X_df = df[present_cols].apply(pd.to_numeric, errors="coerce").dropna()
    X_df = X_df[np.all(np.isfinite(X_df.to_numpy(dtype=np.float64)), axis=1)]
    X = X_df.to_numpy(dtype=np.float64)
    load_ms = ms_since(t_load)

    ben_ms_list: list[float] = []
    fit_ms_list: list[float] = []
    score_ms_list: list[float] = []
    tot_ms_list: list[float] = []
    last_benford: dict[str, object] = {}
    last_if: dict[str, object] = {}
    cold_total_ms = 0.0

    for r in range(runs):
        t0 = time.perf_counter()
        last_benford = analyze_benford_suite(amounts, include_all_digits=True)
        b_ms = ms_since(t0)
        last_if, f_ms, s_ms = run_iforest(
            X,
            num_trees=num_trees,
            subsample_size=256,
            seed=42,
            score_threshold=0.60,
            top=20,
            include_full_scores=False,
        )
        if r == 0:
            cold_total_ms = ms_since(t_cold)
        ben_ms_list.append(b_ms)
        fit_ms_list.append(f_ms)
        score_ms_list.append(s_ms)
        tot_ms_list.append(b_ms + f_ms + s_ms)

    return {
        "name": "fdic_call_reports",
        "input": str(path),
        "dataset_mode": "fdic_call_reports",
        "benford_column": "total_assets",
        "runs": runs,
        "cold_total_ms": cold_total_ms,
        "cold_load_ms": load_ms,
        "cold_compute_ms": tot_ms_list[0],
        "median_ms": float(np.median(tot_ms_list)),
        "compute_runs_ms": tot_ms_list,
        "peak_rss_mb": peak_rss_mb(),
        "stage_timings": {
            "benford": _timing_stats(ben_ms_list),
            "iforest_fit": _timing_stats(fit_ms_list),
            "iforest_score": _timing_stats(score_ms_list),
            "total_compute": _timing_stats(tot_ms_list),
        },
        "results": {
            "benford": last_benford,
            "iforest": last_if,
        },
    }


def main() -> None:
    bench_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Independent Python benchmark and parity oracle for amlgraph-rs.")
    parser.add_argument("--data-dir", type=Path, default=bench_dir / "data")
    parser.add_argument("--output", type=Path, default=bench_dir / "python_results.json")
    parser.add_argument(
        "--datasets",
        type=str,
        default="parity,scale,cms,fdic",
        help="Comma-separated subset of parity,scale,cms,fdic",
    )
    parser.add_argument("--parity-runs", type=int, default=1)
    parser.add_argument("--scale-runs", type=int, default=3)
    parser.add_argument("--real-runs", type=int, default=3)
    parser.add_argument("--trees", type=int, default=200)
    args = parser.parse_args()

    selected = {x.strip() for x in args.datasets.split(",") if x.strip()}
    meta_path = args.data_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    real_dir = Path(os.environ.get("REAL_DATA_DIR", "")) if os.environ.get("REAL_DATA_DIR") else None

    out: dict[str, object] = {
        "engine": "python",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": __import__("scipy").__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": __import__("sklearn").__version__,
        "datasets": {},
    }
    ds_out = out["datasets"]
    assert isinstance(ds_out, dict)

    if "parity" in selected:
        p_csv = args.data_dir / "parity.csv"
        p_seeds = meta.get("parity", {}).get("canonical_ppr_seeds")
        ds_out["parity"] = benchmark_graph_dataset(
            name="parity",
            path=p_csv,
            mode="transaction_graph",
            runs=args.parity_runs,
            ppr_seed_spec=p_seeds,
            run_temporal_cycles=True,
            max_chains=None,
            num_trees=args.trees,
            include_full=True,
        )

    if "scale" in selected:
        s_csv = args.data_dir / "scale.csv"
        s_seeds = meta.get("scale", {}).get("canonical_ppr_seeds")
        ds_out["scale"] = benchmark_graph_dataset(
            name="scale",
            path=s_csv,
            mode="transaction_graph",
            runs=args.scale_runs,
            ppr_seed_spec=s_seeds,
            run_temporal_cycles=False,
            max_chains=50_000,
            num_trees=args.trees,
            include_full=False,
        )

    if "cms" in selected and real_dir is not None:
        cms_csv = real_dir / "cms_open_payments_real.csv"
        if cms_csv.is_file():
            ds_out["cms_open_payments"] = benchmark_graph_dataset(
                name="cms_open_payments",
                path=cms_csv,
                mode="cms_open_payments",
                runs=args.real_runs,
                ppr_seed_spec=None,
                run_temporal_cycles=True,
                max_chains=None,
                num_trees=args.trees,
                include_full=True,
            )

    if "fdic" in selected and real_dir is not None:
        fdic_csv = real_dir / "fdic_call_reports_real.csv"
        if fdic_csv.is_file():
            ds_out["fdic_call_reports"] = benchmark_fdic_dataset(
                path=fdic_csv,
                runs=args.real_runs,
                num_trees=args.trees,
            )

    if "scale" in ds_out:
        out["scale_ms_median"] = float(ds_out["scale"]["median_ms"])  # type: ignore[index]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    summary = {
        k: {
            "median_ms": v["median_ms"],
            "cold_total_ms": v["cold_total_ms"],
            "peak_rss_mb": v["peak_rss_mb"],
            "runs": v["runs"],
        }
        for k, v in ds_out.items()
    }
    print(json.dumps({"output": str(args.output), "scale_ms_median": out.get("scale_ms_median"), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
