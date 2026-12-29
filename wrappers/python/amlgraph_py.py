"""Zero-extra-crate Python wrapper for the pure-Rust ``amlgraph`` CLI binary.

Provides automatic CSV/JSON marshaling and NumPy array return types for all
estimators exposed by ``amlgraph-cli`` (binary ``amlgraph``):

- ``estimate``: Full AML estimator suite (Benford, structuring, motifs,
  PageRank, Personalized PageRank, 16-feature Isolation Forest).
- ``benford``: Benford's Law D1/D2/D12 chi-square, G-test, Nigrini MAD,
  continuity-corrected Z-statistics, and Mantissa Arc Test.
- ``structuring``: Exact O(V + E) fan-in / fan-out smurfing detection near
  the $10,000 BSA CTR threshold.
- ``motifs``: Bounded-length elementary cycles and temporal layering chains.
- ``pagerank`` / ``ppr``: Multi-threaded sparse power-iteration PageRank and
  Personalized PageRank risk propagation.
- ``iforest``: Multi-threaded Liu-Ting-Zhou (2008) Isolation Forest on any
  2D NumPy array, DataFrame, dict, or CSV file.
- ``pipeline``: End-to-end 16-feature Weber et al. (2019) account matrix +
  Isolation Forest scoring.

Only the Python standard library and ``numpy`` are required (``pandas``
DataFrames are supported via duck typing without importing ``pandas``).

Examples
--------
Run directly with ``python3 -m doctest wrappers/python/amlgraph_py.py`` or
``python3 wrappers/python/amlgraph_py.py`` after ``cargo build --release``:

>>> import numpy as np
>>> import amlgraph_py as ag
>>> tx = {
...     "src": [
...         "M1", "M2", "M3", "HUB", "S1", "S2",
...         "B1", "B2", "B3", "B4", "B5", "B6",
...     ],
...     "dst": [
...         "HUB", "HUB", "HUB", "S1", "S2", "HUB",
...         "B2", "B3", "B4", "B5", "B6", "B1",
...     ],
...     "amount": [
...         9200.0, 9450.0, 9800.0, 27500.0, 26800.0, 26100.0,
...         145.5, 289.0, 412.3, 625.0, 1250.0, 3420.0,
...     ],
...     "timestamp": [
...         1000, 2000, 3000, 4000, 5000, 6000,
...         10000, 11000, 12000, 13000, 14000, 15000,
...     ],
... }
>>> est = ag.estimate(tx, seeds="HUB:1.0", trees=50, threads=2, full_vectors=True)
>>> est.structuring.fan_in_count
1
>>> est.motifs.topological_total_cycles >= 1
True
>>> bool(est.pagerank.converged and np.isclose(est.pagerank.scores.sum(), 1.0))
True
>>> est.iforest.scores.shape == (est.graph_summary["num_vertices"],)
True
>>> rng = np.random.default_rng(7)
>>> X = np.vstack([rng.normal(0.0, 1.0, size=(80, 3)), [[12.0, -10.0, 15.0]]])
>>> ifr = ag.iforest(X, trees=100, subsample=64, seed=42, threads=2)
>>> int(np.argmax(ifr.scores)) == 80
True
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "AmlGraphClient",
    "AmlgraphBinaryNotFoundError",
    "AmlgraphError",
    "BenfordResult",
    "BenfordTable",
    "EstimateResult",
    "IForestResult",
    "MotifsResult",
    "PageRankResult",
    "PipelineResult",
    "StructuringResult",
    "benford",
    "estimate",
    "find_binary",
    "iforest",
    "motifs",
    "pagerank",
    "pipeline",
    "ppr",
    "structuring",
    "version",
]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
StrArray = NDArray[np.str_]

_EXE_SUFFIX = ".exe" if sys.platform == "win32" else ""
_BIN_NAMES = (f"amlgraph{_EXE_SUFFIX}", f"amlgraph-cli{_EXE_SUFFIX}")
_MAX_TOP_ALL = 10_000_000


class AmlgraphError(RuntimeError):
    """Raised when the ``amlgraph`` binary exits with a non-zero status."""

    def __init__(self, returncode: int, stderr: str, command: Sequence[str]) -> None:
        self.returncode = returncode
        self.stderr = stderr.strip()
        self.command = list(command)
        msg = f"amlgraph exited with status {returncode}: {self.stderr or '(no stderr)'}"
        super().__init__(msg)


class AmlgraphBinaryNotFoundError(FileNotFoundError):
    """Raised when the compiled Rust ``amlgraph`` binary cannot be located."""


# ---------------------------------------------------------------------------
# Binary Discovery & Subprocess Execution
# ---------------------------------------------------------------------------


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled Rust ``amlgraph`` executable.

    Resolution order:
    1. Explicit ``binary`` argument.
    2. ``AMLGRAPH_BIN`` environment variable.
    3. ``CARGO_TARGET_DIR/{release,debug}/{amlgraph,amlgraph-cli}``.
    4. Workspace ``target/{release,debug}/{amlgraph,amlgraph-cli}`` walking up
       from this module and the current working directory.
    5. ``PATH`` lookup for ``amlgraph`` and ``amlgraph-cli``.
    """
    if binary is not None:
        p = Path(binary).expanduser()
        if _is_executable(p):
            return p.resolve()
        raise AmlgraphBinaryNotFoundError(
            f"Explicit amlgraph binary not found or not executable: {p}"
        )

    env_bin = os.environ.get("AMLGRAPH_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if _is_executable(p):
            return p.resolve()
        raise AmlgraphBinaryNotFoundError(
            f"AMLGRAPH_BIN is set but not executable: {p}"
        )

    candidates: list[Path] = []
    target_dir = os.environ.get("CARGO_TARGET_DIR", "").strip()
    if target_dir:
        td = Path(target_dir).expanduser()
        for profile in ("release", "debug"):
            for name in _BIN_NAMES:
                candidates.append(td / profile / name)

    roots: list[Path] = []
    here = Path(__file__).resolve().parent
    cwd = Path.cwd().resolve()
    for base in (here, cwd):
        for anc in (base, *base.parents[:4]):
            if anc not in roots:
                roots.append(anc)

    for root in roots:
        for profile in ("release", "debug"):
            for name in _BIN_NAMES:
                candidates.append(root / "target" / profile / name)

    for cand in candidates:
        if _is_executable(cand):
            return cand.resolve()

    for name in ("amlgraph", "amlgraph-cli"):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise AmlgraphBinaryNotFoundError(
        "Could not locate compiled `amlgraph` binary. Build it with "
        "`cargo build --release` or set AMLGRAPH_BIN=/path/to/amlgraph."
    )


def _run_cli_json(
    subcommand: str,
    args: Sequence[str],
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    bin_path = find_binary(binary)
    cmd = [str(bin_path), subcommand, *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AmlgraphError(proc.returncode, proc.stderr, cmd)
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise AmlgraphError(
            proc.returncode,
            f"failed to decode JSON stdout from amlgraph: {exc}",
            cmd,
        ) from exc
    if not isinstance(parsed, dict):
        raise AmlgraphError(
            proc.returncode,
            f"expected top-level JSON object, got {type(parsed).__name__}",
            cmd,
        )
    return parsed


# ---------------------------------------------------------------------------
# Automatic CSV Marshaling
# ---------------------------------------------------------------------------


def _format_cell(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (bool, np.bool_)):
        return "1" if bool(val) else "0"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return repr(fval) if np.isfinite(fval) else ""
    return str(val)


def _is_dataframe(obj: Any) -> bool:
    return hasattr(obj, "to_csv") and hasattr(obj, "columns") and callable(obj.to_csv)


def _read_csv_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        row = next(reader, None)
        return [c.strip() for c in row] if row else []


@contextmanager
def _marshal_input_csv(
    data: Any,
    *,
    default_columns: Sequence[str] | None = None,
    single_column_name: str | None = None,
) -> Iterator[tuple[Path, list[str], int | None]]:
    """Yield ``(csv_path, headers, row_count_or_none)`` with automatic cleanup."""
    if isinstance(data, (str, os.PathLike)):
        p = Path(data).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Input CSV file not found: {p}")
        yield p, _read_csv_header(p), None
        return

    with tempfile.TemporaryDirectory(prefix="amlgraph_py_") as tmpdir:
        csv_path = Path(tmpdir) / "input.csv"

        if _is_dataframe(data):
            headers = [str(c) for c in data.columns]
            data.to_csv(csv_path, index=False)
            yield csv_path, headers, len(data)
            return

        if isinstance(data, Mapping):
            headers = [str(k) for k in data]
            if not headers:
                raise ValueError("Input mapping must contain at least one column.")
            cols = [list(v) for v in data.values()]
            n_rows = len(cols[0])
            if any(len(c) != n_rows for c in cols):
                raise ValueError("All columns in input mapping must have equal length.")
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(headers)
                for i in range(n_rows):
                    writer.writerow([_format_cell(c[i]) for c in cols])
            yield csv_path, headers, n_rows
            return

        if isinstance(data, np.ndarray):
            arr = data
            if arr.ndim == 1:
                col_name = single_column_name or (
                    default_columns[0] if default_columns else "amount"
                )
                headers = [col_name]
                with csv_path.open("w", encoding="utf-8", newline="") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(headers)
                    for val in arr.tolist():
                        writer.writerow([_format_cell(val)])
                yield csv_path, headers, int(arr.shape[0])
                return
            if arr.ndim == 2:
                n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
                if default_columns is not None:
                    if len(default_columns) != n_cols:
                        raise ValueError(
                            f"Expected {len(default_columns)} columns, got ndarray with {n_cols}."
                        )
                    headers = [str(c) for c in default_columns]
                else:
                    headers = [f"x{j}" for j in range(n_cols)]
                with csv_path.open("w", encoding="utf-8", newline="") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(headers)
                    for row in arr.tolist():
                        writer.writerow([_format_cell(v) for v in row])
                yield csv_path, headers, n_rows
                return
            raise ValueError(f"Expected 1D or 2D NumPy array, got ndim={arr.ndim}.")

        if isinstance(data, Sequence) and not isinstance(data, (bytes, bytearray)):
            if len(data) == 0:
                raise ValueError("Input sequence is empty.")
            first = data[0]
            if isinstance(first, Mapping):
                headers = [str(k) for k in first]
                with csv_path.open("w", encoding="utf-8", newline="") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(headers)
                    for row in data:
                        writer.writerow([_format_cell(row.get(k)) for k in headers])
                yield csv_path, headers, len(data)
                return
            if isinstance(first, (tuple, list, np.ndarray)):
                n_cols = len(first)
                if default_columns is not None and len(default_columns) == n_cols:
                    headers = [str(c) for c in default_columns]
                elif n_cols == 3:
                    headers = ["src", "dst", "amount"]
                elif n_cols == 4:
                    headers = ["src", "dst", "amount", "timestamp"]
                else:
                    headers = [f"x{j}" for j in range(n_cols)]
                with csv_path.open("w", encoding="utf-8", newline="") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(headers)
                    for row in data:
                        writer.writerow([_format_cell(v) for v in row])
                yield csv_path, headers, len(data)
                return
            # 1D numeric sequence (e.g. list of floats for benford)
            col_name = single_column_name or (
                default_columns[0] if default_columns else "amount"
            )
            headers = [col_name]
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(headers)
                for val in data:
                    writer.writerow([_format_cell(val)])
            yield csv_path, headers, len(data)
            return

        raise TypeError(
            "Unsupported input type. Pass a CSV path, pandas DataFrame, dict of "
            "sequences, 1D/2D NumPy array, or sequence of rows."
        )


def _format_seeds(
    seeds: str | Mapping[str, float] | Sequence[str | tuple[str, float]],
) -> str:
    if isinstance(seeds, str):
        return seeds
    if isinstance(seeds, Mapping):
        return ",".join(f"{acct}:{float(w)!r}" for acct, w in seeds.items())
    parts: list[str] = []
    for item in seeds:
        if isinstance(item, str):
            parts.append(item)
        else:
            acct, weight = item
            parts.append(f"{acct}:{float(weight)!r}")
    return ",".join(parts)


def _resolve_timestamp_col(
    timestamp: str | bool | None,
    headers: Sequence[str],
) -> str | None:
    if timestamp is False:
        return None
    if isinstance(timestamp, str):
        return timestamp if timestamp else None
    # Auto-detect canonical timestamp columns when timestamp is None/True.
    for cand in ("timestamp", "ts", "date", "date_of_payment", "time"):
        if cand in headers:
            return cand
    return None


# ---------------------------------------------------------------------------
# Structured Result Types (NumPy-First)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenfordTable:
    """Single Benford digit distribution table (D1, D2, or D12) as NumPy arrays."""

    n_valid: int
    degrees_of_freedom: int
    chi2_stat: float
    chi2_pvalue: float
    g_stat: float
    g_pvalue: float
    mad: float
    conformity: str
    digits: IntArray
    observed_counts: IntArray
    expected_counts: FloatArray
    observed_props: FloatArray
    expected_props: FloatArray
    deviations: FloatArray
    z_statistics: FloatArray
    z_pvalues: FloatArray
    is_full_table: bool


@dataclass(frozen=True)
class BenfordResult:
    """Complete Benford's Law forensic suite (D1, D2, D12, and Mantissa Arc Test)."""

    total_input: int
    used_count: int
    excluded_non_finite: int
    excluded_non_positive: int
    excluded_below_min: int
    first_digit: BenfordTable
    second_digit: BenfordTable
    first_two_digits: BenfordTable
    mantissa_l2: float
    mantissa_pvalue: float
    mean_mantissa: float
    variance_mantissa: float
    order_of_magnitude: float
    raw: dict[str, Any]


@dataclass(frozen=True)
class StructuringResult:
    """Exact O(V + E) fan-in / fan-out structuring (smurfing) report."""

    num_vertices: int | None
    num_edges: int | None
    total_band_edges_scanned: int
    fan_in_count: int
    fan_out_count: int
    fan_in_accounts: StrArray
    fan_in_vertices: IntArray
    fan_in_tx_counts: IntArray
    fan_in_distinct_counterparties: IntArray
    fan_in_totals: FloatArray
    fan_in_intensities: FloatArray
    fan_out_accounts: StrArray
    fan_out_vertices: IntArray
    fan_out_tx_counts: IntArray
    fan_out_distinct_counterparties: IntArray
    fan_out_totals: FloatArray
    fan_out_intensities: FloatArray
    top_fan_in: list[dict[str, Any]]
    top_fan_out: list[dict[str, Any]]
    raw: dict[str, Any]


@dataclass(frozen=True)
class MotifsResult:
    """Bounded-length elementary cycle and temporal layering chain counts."""

    topological_total_cycles: int
    topological_truncated: bool
    cycle_lengths: IntArray
    cycle_counts: IntArray
    total_layering_chains: int
    layering_truncated: bool
    layering_hops: IntArray
    layering_counts: IntArray
    temporal_total_cycles: int | None
    temporal_truncated: bool | None
    raw: dict[str, Any]


@dataclass(frozen=True)
class PageRankResult:
    """Sparse PageRank or Personalized PageRank output with NumPy score vectors."""

    num_vertices: int
    num_edges: int
    iterations: int
    converged: bool
    residual_l1: float
    error_bound_l1: float
    dangling_mass: float
    sum_scores: float
    accounts: StrArray
    vertices: IntArray
    scores: FloatArray
    is_full_vector: bool
    seeds: list[dict[str, Any]] | None
    raw: dict[str, Any]


@dataclass(frozen=True)
class IForestResult:
    """Liu-Ting-Zhou (2008) Isolation Forest anomaly scores as NumPy arrays."""

    num_rows: int
    num_trees: int
    effective_subsample_size: int
    seed: int
    c_psi: float
    threshold_used: float
    flagged_count: int
    mean_score: float
    std_score: float
    min_score: float
    max_score: float
    scores: FloatArray
    mean_path_lengths: FloatArray | None
    flagged: BoolArray
    rows: IntArray
    accounts: StrArray | None
    is_full_vector: bool
    top_anomalies: list[dict[str, Any]]
    raw: dict[str, Any]


@dataclass(frozen=True)
class PipelineResult:
    """End-to-end 16-feature Weber et al. (2019) graph pipeline + Isolation Forest."""

    num_accounts: int
    num_transactions: int
    num_features: int
    flagged_accounts: int
    accounts: StrArray
    vertices: IntArray
    anomaly_scores: FloatArray
    mean_path_lengths: FloatArray
    raw: dict[str, Any]


@dataclass(frozen=True)
class EstimateResult:
    """Unified output from ``estimate`` or ``parity`` full AML suite."""

    command: str
    dataset_mode: str
    threads_effective: int
    elapsed_ms: float
    load_ms: float
    timings_ms: dict[str, float]
    graph_summary: dict[str, Any] | None
    account_ids: StrArray | None
    benford: BenfordResult
    structuring: StructuringResult | None
    motifs: MotifsResult | None
    pagerank: PageRankResult | None
    ppr: PageRankResult | None
    iforest: IForestResult | None
    raw: dict[str, Any]


# ---------------------------------------------------------------------------
# JSON -> NumPy Decoders
# ---------------------------------------------------------------------------


def _parse_benford_table(obj: dict[str, Any]) -> BenfordTable:
    is_full = "digits" in obj
    rows = obj.get("digits") if is_full else obj.get("top_z_digits", [])
    return BenfordTable(
        n_valid=int(obj["n_valid"]),
        degrees_of_freedom=int(obj["degrees_of_freedom"]),
        chi2_stat=float(obj["chi2_stat"]),
        chi2_pvalue=float(obj["chi2_pvalue"]),
        g_stat=float(obj["g_stat"]),
        g_pvalue=float(obj["g_pvalue"]),
        mad=float(obj["mad"]),
        conformity=str(obj["conformity"]),
        digits=np.asarray([r["digit"] for r in rows], dtype=np.int64),
        observed_counts=np.asarray([r["observed_count"] for r in rows], dtype=np.int64),
        expected_counts=np.asarray(
            [r["expected_count"] for r in rows], dtype=np.float64
        ),
        observed_props=np.asarray([r["observed_prop"] for r in rows], dtype=np.float64),
        expected_props=np.asarray([r["expected_prop"] for r in rows], dtype=np.float64),
        deviations=np.asarray([r["deviation"] for r in rows], dtype=np.float64),
        z_statistics=np.asarray([r["z_statistic"] for r in rows], dtype=np.float64),
        z_pvalues=np.asarray([r["z_pvalue"] for r in rows], dtype=np.float64),
        is_full_table=is_full,
    )


def _parse_benford_result(obj: dict[str, Any], raw: dict[str, Any]) -> BenfordResult:
    arc = obj["mantissa_arc"]
    return BenfordResult(
        total_input=int(obj["total_input"]),
        used_count=int(obj["used_count"]),
        excluded_non_finite=int(obj["excluded_non_finite"]),
        excluded_non_positive=int(obj["excluded_non_positive"]),
        excluded_below_min=int(obj["excluded_below_min"]),
        first_digit=_parse_benford_table(obj["first_digit"]),
        second_digit=_parse_benford_table(obj["second_digit"]),
        first_two_digits=_parse_benford_table(obj["first_two_digits"]),
        mantissa_l2=float(arc["l2_stat"]),
        mantissa_pvalue=float(arc["rayleigh_pvalue"]),
        mean_mantissa=float(arc["mean_mantissa"]),
        variance_mantissa=float(arc["variance_mantissa"]),
        order_of_magnitude=float(arc["order_of_magnitude"]),
        raw=raw,
    )


def _parse_alert_arrays(
    alerts: Sequence[dict[str, Any]],
) -> tuple[StrArray, IntArray, IntArray, IntArray, FloatArray, FloatArray]:
    return (
        np.asarray([a["account"] for a in alerts], dtype=str),
        np.asarray([a["vertex"] for a in alerts], dtype=np.int64),
        np.asarray([a["tx_count"] for a in alerts], dtype=np.int64),
        np.asarray([a["distinct_counterparties"] for a in alerts], dtype=np.int64),
        np.asarray([a["total_amount"] for a in alerts], dtype=np.float64),
        np.asarray([a["intensity_score"] for a in alerts], dtype=np.float64),
    )


def _parse_structuring_result(
    obj: dict[str, Any],
    raw: dict[str, Any],
    *,
    num_vertices: int | None = None,
    num_edges: int | None = None,
) -> StructuringResult:
    fan_in = list(obj.get("fan_in_alerts", obj.get("top_fan_in", [])))
    fan_out = list(obj.get("fan_out_alerts", obj.get("top_fan_out", [])))
    fi_acct, fi_v, fi_tx, fi_cp, fi_tot, fi_int = _parse_alert_arrays(fan_in)
    fo_acct, fo_v, fo_tx, fo_cp, fo_tot, fo_int = _parse_alert_arrays(fan_out)
    return StructuringResult(
        num_vertices=int(obj["num_vertices"]) if "num_vertices" in obj else num_vertices,
        num_edges=int(obj["num_edges"]) if "num_edges" in obj else num_edges,
        total_band_edges_scanned=int(obj["total_band_edges_scanned"]),
        fan_in_count=int(obj["fan_in_count"]),
        fan_out_count=int(obj["fan_out_count"]),
        fan_in_accounts=fi_acct,
        fan_in_vertices=fi_v,
        fan_in_tx_counts=fi_tx,
        fan_in_distinct_counterparties=fi_cp,
        fan_in_totals=fi_tot,
        fan_in_intensities=fi_int,
        fan_out_accounts=fo_acct,
        fan_out_vertices=fo_v,
        fan_out_tx_counts=fo_tx,
        fan_out_distinct_counterparties=fo_cp,
        fan_out_totals=fo_tot,
        fan_out_intensities=fo_int,
        top_fan_in=fan_in,
        top_fan_out=fan_out,
        raw=raw,
    )


def _parse_pagerank_result(
    obj: dict[str, Any],
    raw: dict[str, Any],
    *,
    account_ids: Sequence[str] | None = None,
    seeds: list[dict[str, Any]] | None = None,
) -> PageRankResult:
    num_vertices = int(obj["num_vertices"])
    if "scores" in obj and obj["scores"] is not None:
        scores = np.asarray(obj["scores"], dtype=np.float64)
        vertices = np.arange(scores.shape[0], dtype=np.int64)
        if account_ids is not None and len(account_ids) == scores.shape[0]:
            accounts = np.asarray(account_ids, dtype=str)
        else:
            accounts = np.asarray([f"v_{i}" for i in range(scores.shape[0])], dtype=str)
        is_full = True
    else:
        top_accts = obj.get("top_accounts", [])
        if len(top_accts) == num_vertices and num_vertices > 0:
            # Reconstruct exact vertex-ordered vector when all V accounts were returned.
            scores = np.empty(num_vertices, dtype=np.float64)
            accts_buf = [""] * num_vertices
            for item in top_accts:
                v = int(item["vertex"])
                scores[v] = float(item["score"])
                accts_buf[v] = str(item["account"])
            vertices = np.arange(num_vertices, dtype=np.int64)
            accounts = np.asarray(accts_buf, dtype=str)
            is_full = True
        else:
            accounts = np.asarray([a["account"] for a in top_accts], dtype=str)
            vertices = np.asarray([a["vertex"] for a in top_accts], dtype=np.int64)
            scores = np.asarray([a["score"] for a in top_accts], dtype=np.float64)
            is_full = False

    return PageRankResult(
        num_vertices=num_vertices,
        num_edges=int(obj["num_edges"]),
        iterations=int(obj["iterations"]),
        converged=bool(obj["converged"]),
        residual_l1=float(obj["residual_l1"]),
        error_bound_l1=float(obj["error_bound_l1"]),
        dangling_mass=float(obj["dangling_mass"]),
        sum_scores=float(obj["sum_scores"]),
        accounts=accounts,
        vertices=vertices,
        scores=scores,
        is_full_vector=is_full,
        seeds=seeds,
        raw=raw,
    )


def _parse_iforest_result(
    obj: dict[str, Any],
    raw: dict[str, Any],
    *,
    account_ids: Sequence[str] | None = None,
) -> IForestResult:
    num_rows = int(obj["num_rows"])
    threshold = float(obj["threshold_used"])
    top_anoms = list(obj.get("top_anomalies", []))

    if "scores" in obj and obj["scores"] is not None:
        scores = np.asarray(obj["scores"], dtype=np.float64)
        rows = np.arange(scores.shape[0], dtype=np.int64)
        mean_paths: FloatArray | None = None
        accounts = (
            np.asarray(account_ids, dtype=str)
            if account_ids is not None and len(account_ids) == scores.shape[0]
            else None
        )
        is_full = True
    elif len(top_anoms) == num_rows and num_rows > 0:
        scores = np.empty(num_rows, dtype=np.float64)
        paths_buf = np.empty(num_rows, dtype=np.float64)
        has_acct = "account" in top_anoms[0]
        accts_buf = [""] * num_rows if has_acct else None
        for item in top_anoms:
            r = int(item["row"])
            scores[r] = float(item["score"])
            paths_buf[r] = float(item["mean_path_length"])
            if accts_buf is not None:
                accts_buf[r] = str(item["account"])
        rows = np.arange(num_rows, dtype=np.int64)
        mean_paths = paths_buf
        accounts = np.asarray(accts_buf, dtype=str) if accts_buf is not None else None
        is_full = True
    else:
        rows = np.asarray([a["row"] for a in top_anoms], dtype=np.int64)
        scores = np.asarray([a["score"] for a in top_anoms], dtype=np.float64)
        mean_paths = np.asarray(
            [a["mean_path_length"] for a in top_anoms], dtype=np.float64
        )
        accounts = (
            np.asarray([a["account"] for a in top_anoms], dtype=str)
            if top_anoms and "account" in top_anoms[0]
            else None
        )
        is_full = False

    return IForestResult(
        num_rows=num_rows,
        num_trees=int(obj["num_trees"]),
        effective_subsample_size=int(obj["effective_subsample_size"]),
        seed=int(obj["seed"]),
        c_psi=float(obj["c_psi"]),
        threshold_used=threshold,
        flagged_count=int(obj["flagged_count"]),
        mean_score=float(obj["mean_score"]),
        std_score=float(obj["std_score"]),
        min_score=float(obj["min_score"]),
        max_score=float(obj["max_score"]),
        scores=scores,
        mean_path_lengths=mean_paths,
        flagged=np.asarray(scores >= threshold, dtype=np.bool_),
        rows=rows,
        accounts=accounts,
        is_full_vector=is_full,
        top_anomalies=top_anoms,
        raw=raw,
    )


# ---------------------------------------------------------------------------
# Public Functional API
# ---------------------------------------------------------------------------


def version(binary: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return ``amlgraph`` binary metadata (name, version, dependencies=0)."""
    return _run_cli_json("version", [], binary=binary)


def benford(
    data: Any,
    column: str = "amount",
    *,
    min_value: float | None = None,
    use_abs: bool = False,
    threads: int = 0,
    full_digits: bool = True,
    binary: str | os.PathLike[str] | None = None,
) -> BenfordResult:
    """Run Benford's Law D1/D2/D12 chi-square, MAD, Z-stats, and Mantissa Arc Test.

    Accepts a CSV path, pandas DataFrame, dict of columns, 1D NumPy array, or
    numeric sequence. When ``full_digits=True`` (default) and neither
    ``min_value`` nor ``use_abs`` is set, invokes ``amlgraph parity --column``
    so all 9 (D1), 10 (D2), and 90 (D12) digit rows are returned as NumPy arrays.
    """
    with _marshal_input_csv(data, single_column_name=column) as (csv_path, headers, _):
        target_col = column if column in headers else headers[0]
        if full_digits and min_value is None and not use_abs:
            args = [
                "--input",
                str(csv_path),
                "--column",
                target_col,
                "--threads",
                str(int(threads)),
            ]
            raw = _run_cli_json("parity", args, binary=binary)
            return _parse_benford_result(raw["benford"], raw)

        args = [
            "--input",
            str(csv_path),
            "--column",
            target_col,
            "--threads",
            str(int(threads)),
        ]
        if min_value is not None:
            args.extend(["--min-value", repr(float(min_value))])
        if use_abs:
            args.append("--abs")
        raw = _run_cli_json("benford", args, binary=binary)
        return _parse_benford_result(raw, raw)


def structuring(
    data: Any,
    *,
    src: str = "src",
    dst: str = "dst",
    amount: str = "amount",
    timestamp: str | bool | None = None,
    min_amount: float | None = None,
    max_amount: float | None = None,
    window: int | None = None,
    min_tx: int | None = None,
    min_cp: int | None = None,
    top: int = 100,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> StructuringResult:
    """Detect exact O(V + E) fan-in and fan-out structuring (smurfing) alerts."""
    with _marshal_input_csv(data) as (csv_path, headers, _):
        args = [
            "--input",
            str(csv_path),
            "--src",
            src,
            "--dst",
            dst,
            "--amount",
            amount,
            "--top",
            str(int(top)),
            "--threads",
            str(int(threads)),
        ]
        ts_col = _resolve_timestamp_col(timestamp, headers)
        if ts_col is not None:
            args.extend(["--timestamp", ts_col])
        if min_amount is not None:
            args.extend(["--min-amount", repr(float(min_amount))])
        if max_amount is not None:
            args.extend(["--max-amount", repr(float(max_amount))])
        if window is not None:
            args.extend(["--window", str(int(window))])
        if min_tx is not None:
            args.extend(["--min-tx", str(int(min_tx))])
        if min_cp is not None:
            args.extend(["--min-cp", str(int(min_cp))])

        raw = _run_cli_json("structuring", args, binary=binary)
        return _parse_structuring_result(raw, raw)


def motifs(
    data: Any,
    *,
    src: str = "src",
    dst: str = "dst",
    amount: str = "amount",
    timestamp: str | bool | None = None,
    mode: str = "topological",
    max_length: int = 4,
    max_hops: int = 6,
    max_results: int | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> MotifsResult:
    """Enumerate bounded-length elementary cycles and temporal layering chains."""
    with _marshal_input_csv(data) as (csv_path, headers, _):
        args = [
            "--input",
            str(csv_path),
            "--src",
            src,
            "--dst",
            dst,
            "--amount",
            amount,
            "--mode",
            mode,
            "--max-length",
            str(int(max_length)),
            "--max-hops",
            str(int(max_hops)),
            "--threads",
            str(int(threads)),
        ]
        ts_col = _resolve_timestamp_col(timestamp, headers)
        if ts_col is not None:
            args.extend(["--timestamp", ts_col])
        if max_results is not None:
            args.extend(["--max-results", str(int(max_results))])

        raw = _run_cli_json("motifs", args, binary=binary)
        by_len = raw.get("cycles_by_length", [])
        by_hops = raw.get("layering_by_hops", [])
        return MotifsResult(
            topological_total_cycles=int(raw["total_cycles"]),
            topological_truncated=bool(raw["cycles_truncated"]),
            cycle_lengths=np.asarray([r["length"] for r in by_len], dtype=np.int64),
            cycle_counts=np.asarray([r["count"] for r in by_len], dtype=np.int64),
            total_layering_chains=int(raw["total_layering_chains"]),
            layering_truncated=bool(raw["layering_truncated"]),
            layering_hops=np.asarray([r["hops"] for r in by_hops], dtype=np.int64),
            layering_counts=np.asarray([r["count"] for r in by_hops], dtype=np.int64),
            temporal_total_cycles=None,
            temporal_truncated=None,
            raw=raw,
        )


def pagerank(
    data: Any,
    *,
    src: str = "src",
    dst: str = "dst",
    amount: str = "amount",
    timestamp: str | bool | None = None,
    damping: float = 0.85,
    tol: float = 1e-12,
    weights: str = "amount",
    top: int | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> PageRankResult:
    """Compute global sparse power-iteration PageRank on a payment multigraph.

    When ``top is None`` (default), returns the full vertex-ordered score vector
    as a NumPy ``float64`` array aligned with ``result.accounts``.
    """
    with _marshal_input_csv(data) as (csv_path, headers, _):
        top_arg = _MAX_TOP_ALL if top is None else int(top)
        args = [
            "--input",
            str(csv_path),
            "--src",
            src,
            "--dst",
            dst,
            "--amount",
            amount,
            "--damping",
            repr(float(damping)),
            "--tol",
            repr(float(tol)),
            "--weights",
            weights,
            "--top",
            str(top_arg),
            "--threads",
            str(int(threads)),
        ]
        ts_col = _resolve_timestamp_col(timestamp, headers)
        if ts_col is not None:
            args.extend(["--timestamp", ts_col])

        raw = _run_cli_json("pagerank", args, binary=binary)
        return _parse_pagerank_result(raw, raw)


def ppr(
    data: Any,
    seeds: str | Mapping[str, float] | Sequence[str | tuple[str, float]],
    *,
    src: str = "src",
    dst: str = "dst",
    amount: str = "amount",
    timestamp: str | bool | None = None,
    damping: float = 0.85,
    tol: float = 1e-12,
    weights: str = "amount",
    dangling: str = "personalization",
    top: int | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> PageRankResult:
    """Propagate Personalized PageRank risk from flagged seed accounts."""
    with _marshal_input_csv(data) as (csv_path, headers, _):
        top_arg = _MAX_TOP_ALL if top is None else int(top)
        args = [
            "--input",
            str(csv_path),
            "--seeds",
            _format_seeds(seeds),
            "--src",
            src,
            "--dst",
            dst,
            "--amount",
            amount,
            "--damping",
            repr(float(damping)),
            "--tol",
            repr(float(tol)),
            "--weights",
            weights,
            "--dangling",
            dangling,
            "--top",
            str(top_arg),
            "--threads",
            str(int(threads)),
        ]
        ts_col = _resolve_timestamp_col(timestamp, headers)
        if ts_col is not None:
            args.extend(["--timestamp", ts_col])

        raw = _run_cli_json("ppr", args, binary=binary)
        return _parse_pagerank_result(raw, raw)


def iforest(
    data: Any,
    columns: Sequence[str] | None = None,
    *,
    trees: int = 200,
    subsample: int = 256,
    seed: int | None = None,
    contamination: float | None = None,
    exact_harmonic: bool = False,
    top: int | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> IForestResult:
    """Score tabular data with multi-threaded Liu-Ting-Zhou (2008) Isolation Forest.

    Accepts a 2D NumPy array, pandas DataFrame, dict of arrays, or CSV path.
    When ``top is None`` (default), returns ``scores``, ``mean_path_lengths``,
    and ``flagged`` aligned to the original row ordering ``0..N-1``.
    """
    with _marshal_input_csv(data, default_columns=columns) as (
        csv_path,
        headers,
        n_rows,
    ):
        selected = list(columns) if columns is not None else list(headers)
        if not selected:
            raise ValueError("No feature columns available for Isolation Forest.")
        top_arg = (
            (n_rows if n_rows is not None else _MAX_TOP_ALL)
            if top is None
            else int(top)
        )
        args = [
            "--input",
            str(csv_path),
            "--columns",
            ",".join(selected),
            "--trees",
            str(int(trees)),
            "--subsample",
            str(int(subsample)),
            "--top",
            str(top_arg),
            "--threads",
            str(int(threads)),
        ]
        if seed is not None:
            args.extend(["--seed", str(int(seed))])
        if contamination is not None:
            args.extend(["--contamination", repr(float(contamination))])
        if exact_harmonic:
            args.append("--exact-harmonic")

        raw = _run_cli_json("iforest", args, binary=binary)
        return _parse_iforest_result(raw, raw)


def pipeline(
    data: Any,
    *,
    src: str = "src",
    dst: str = "dst",
    amount: str = "amount",
    timestamp: str | bool | None = None,
    seeds: str | Mapping[str, float] | Sequence[str | tuple[str, float]] | None = None,
    trees: int = 200,
    standardize: bool = False,
    top: int | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> PipelineResult:
    """Run 16-feature Weber et al. (2019) account extraction + Isolation Forest."""
    with _marshal_input_csv(data) as (csv_path, headers, _):
        top_arg = _MAX_TOP_ALL if top is None else int(top)
        args = [
            "--input",
            str(csv_path),
            "--src",
            src,
            "--dst",
            dst,
            "--amount",
            amount,
            "--trees",
            str(int(trees)),
            "--top",
            str(top_arg),
            "--threads",
            str(int(threads)),
        ]
        ts_col = _resolve_timestamp_col(timestamp, headers)
        if ts_col is not None:
            args.extend(["--timestamp", ts_col])
        if seeds is not None:
            args.extend(["--seeds", _format_seeds(seeds)])
        if standardize:
            args.append("--standardize")

        raw = _run_cli_json("pipeline", args, binary=binary)
        items = raw.get("top_anomalous_accounts", [])
        return PipelineResult(
            num_accounts=int(raw["num_accounts"]),
            num_transactions=int(raw["num_transactions"]),
            num_features=int(raw["num_features"]),
            flagged_accounts=int(raw["flagged_accounts"]),
            accounts=np.asarray([r["account"] for r in items], dtype=str),
            vertices=np.asarray([r["vertex"] for r in items], dtype=np.int64),
            anomaly_scores=np.asarray([r["anomaly_score"] for r in items], dtype=np.float64),
            mean_path_lengths=np.asarray(
                [r["mean_path_length"] for r in items], dtype=np.float64
            ),
            raw=raw,
        )


def estimate(
    data: Any,
    *,
    src: str | None = None,
    dst: str | None = None,
    amount: str | None = None,
    timestamp: str | None = None,
    column: str | None = None,
    seeds: str | Mapping[str, float] | Sequence[str | tuple[str, float]] | None = None,
    trees: int = 200,
    damping: float = 0.85,
    tol: float = 1e-12,
    weights: str = "amount",
    dangling: str = "personalization",
    max_length: int = 4,
    max_hops: int = 6,
    max_results: int | None = None,
    seed: int | None = None,
    standardize: bool = False,
    top: int = 10,
    threads: int = 0,
    full_vectors: bool = False,
    binary: str | os.PathLike[str] | None = None,
) -> EstimateResult:
    """Run the full AML estimator suite on a graph, CMS, FDIC, or numeric CSV.

    Set ``full_vectors=True`` to invoke ``amlgraph parity`` and receive full
    ``V``-length PageRank, PPR, and Isolation Forest score arrays (for
    ``V <= 10,000``) plus complete Benford digit tables.
    """
    with _marshal_input_csv(data, single_column_name=column) as (csv_path, _, _):
        subcmd = "parity" if full_vectors else "estimate"
        args = [
            "--input",
            str(csv_path),
            "--trees",
            str(int(trees)),
            "--damping",
            repr(float(damping)),
            "--tol",
            repr(float(tol)),
            "--weights",
            weights,
            "--dangling",
            dangling,
            "--max-length",
            str(int(max_length)),
            "--max-hops",
            str(int(max_hops)),
            "--threads",
            str(int(threads)),
        ]
        if not full_vectors:
            args.extend(["--top", str(int(top))])
            if max_results is not None:
                args.extend(["--max-results", str(int(max_results))])
            if standardize:
                args.append("--standardize")
        if src is not None:
            args.extend(["--src", src])
        if dst is not None:
            args.extend(["--dst", dst])
        if amount is not None:
            args.extend(["--amount", amount])
        if timestamp is not None:
            args.extend(["--timestamp", timestamp])
        if column is not None:
            args.extend(["--column", column])
        if seeds is not None:
            args.extend(["--seeds", _format_seeds(seeds)])
        if seed is not None:
            args.extend(["--seed", str(int(seed))])

        raw = _run_cli_json(subcmd, args, binary=binary)

        acct_ids_raw = raw.get("account_ids")
        acct_ids = (
            np.asarray(acct_ids_raw, dtype=str)
            if isinstance(acct_ids_raw, list)
            else None
        )
        graph_summary = raw.get("graph_summary")
        num_v = int(graph_summary["num_vertices"]) if graph_summary else None
        num_e = int(graph_summary["num_edges"]) if graph_summary else None

        benford_res = _parse_benford_result(raw["benford"], raw)
        struct_res = (
            _parse_structuring_result(
                raw["structuring"], raw, num_vertices=num_v, num_edges=num_e
            )
            if "structuring" in raw and raw["structuring"] is not None
            else None
        )

        motifs_res: MotifsResult | None = None
        if "motifs" in raw and raw["motifs"] is not None:
            m_obj = raw["motifs"]
            topo = m_obj["topological_cycles"]
            lay = m_obj["layering_chains"]
            temp = m_obj.get("temporal_cycles")
            c_by_l = topo.get("count_by_length", [])
            l_by_h = lay.get("count_by_hops", [])
            motifs_res = MotifsResult(
                topological_total_cycles=int(topo["total_cycles"]),
                topological_truncated=bool(topo["truncated"]),
                cycle_lengths=np.asarray([r["length"] for r in c_by_l], dtype=np.int64),
                cycle_counts=np.asarray([r["count"] for r in c_by_l], dtype=np.int64),
                total_layering_chains=int(lay["total_chains"]),
                layering_truncated=bool(lay["truncated"]),
                layering_hops=np.asarray([r["hops"] for r in l_by_h], dtype=np.int64),
                layering_counts=np.asarray([r["count"] for r in l_by_h], dtype=np.int64),
                temporal_total_cycles=(
                    int(temp["total_cycles"]) if isinstance(temp, dict) else None
                ),
                temporal_truncated=(
                    bool(temp["truncated"]) if isinstance(temp, dict) else None
                ),
                raw=raw,
            )

        pr_res = (
            _parse_pagerank_result(raw["pagerank"], raw, account_ids=acct_ids_raw)
            if "pagerank" in raw and raw["pagerank"] is not None
            else None
        )
        ppr_res: PageRankResult | None = None
        if "ppr" in raw and raw["ppr"] is not None:
            ppr_obj = raw["ppr"]
            ppr_res = _parse_pagerank_result(
                ppr_obj["result"],
                raw,
                account_ids=acct_ids_raw,
                seeds=list(ppr_obj.get("seed_accounts", [])),
            )

        if_res = (
            _parse_iforest_result(raw["iforest"], raw, account_ids=acct_ids_raw)
            if "iforest" in raw and raw["iforest"] is not None
            else None
        )

        timings = {k: float(v) for k, v in raw.get("timings_ms", {}).items()}
        return EstimateResult(
            command=str(raw["command"]),
            dataset_mode=str(raw["dataset_mode"]),
            threads_effective=int(raw["threads_effective"]),
            elapsed_ms=float(raw["elapsed_ms"]),
            load_ms=float(raw["load_ms"]),
            timings_ms=timings,
            graph_summary=graph_summary,
            account_ids=acct_ids,
            benford=benford_res,
            structuring=struct_res,
            motifs=motifs_res,
            pagerank=pr_res,
            ppr=ppr_res,
            iforest=if_res,
            raw=raw,
        )


class AmlGraphClient:
    """Stateful wrapper caching the ``amlgraph`` binary path and default thread count."""

    def __init__(
        self,
        binary: str | os.PathLike[str] | None = None,
        *,
        threads: int = 0,
    ) -> None:
        self.binary: Path = find_binary(binary)
        self.threads: int = int(threads)

    def version(self) -> dict[str, Any]:
        return version(binary=self.binary)

    def estimate(self, data: Any, **kwargs: Any) -> EstimateResult:
        kwargs.setdefault("threads", self.threads)
        return estimate(data, binary=self.binary, **kwargs)

    def benford(self, data: Any, column: str = "amount", **kwargs: Any) -> BenfordResult:
        kwargs.setdefault("threads", self.threads)
        return benford(data, column=column, binary=self.binary, **kwargs)

    def structuring(self, data: Any, **kwargs: Any) -> StructuringResult:
        kwargs.setdefault("threads", self.threads)
        return structuring(data, binary=self.binary, **kwargs)

    def motifs(self, data: Any, **kwargs: Any) -> MotifsResult:
        kwargs.setdefault("threads", self.threads)
        return motifs(data, binary=self.binary, **kwargs)

    def pagerank(self, data: Any, **kwargs: Any) -> PageRankResult:
        kwargs.setdefault("threads", self.threads)
        return pagerank(data, binary=self.binary, **kwargs)

    def ppr(self, data: Any, seeds: Any, **kwargs: Any) -> PageRankResult:
        kwargs.setdefault("threads", self.threads)
        return ppr(data, seeds, binary=self.binary, **kwargs)

    def iforest(
        self, data: Any, columns: Sequence[str] | None = None, **kwargs: Any
    ) -> IForestResult:
        kwargs.setdefault("threads", self.threads)
        return iforest(data, columns=columns, binary=self.binary, **kwargs)

    def pipeline(self, data: Any, **kwargs: Any) -> PipelineResult:
        kwargs.setdefault("threads", self.threads)
        return pipeline(data, binary=self.binary, **kwargs)


def _run_self_example() -> None:
    import doctest

    failures, attempted = doctest.testmod(verbose=False)
    if failures:
        raise SystemExit(f"doctest failed: {failures}/{attempted} failures")

    repo_root = Path(__file__).resolve().parents[2]
    parity_csv = repo_root / "benchmarks" / "data" / "parity.csv"
    client = AmlGraphClient(threads=2)
    meta = client.version()
    print(f"amlgraph v{meta['version']} (binary={client.binary}, doctests={attempted}/{attempted} passed)")

    if parity_csv.is_file():
        res = client.estimate(parity_csv, trees=100, full_vectors=True)
        assert res.structuring is not None
        assert res.motifs is not None
        assert res.pagerank is not None
        assert res.iforest is not None
        print(
            f"parity.csv: V={res.graph_summary['num_vertices']}, "
            f"E={res.graph_summary['num_edges']}, "
            f"D1 MAD={res.benford.first_digit.mad:.6f} ({res.benford.first_digit.conformity}), "
            f"structuring=(in:{res.structuring.fan_in_count}, out:{res.structuring.fan_out_count}), "
            f"cycles={res.motifs.topological_total_cycles}, "
            f"PR iters={res.pagerank.iterations}, "
            f"iForest flagged={res.iforest.flagged_count}, "
            f"elapsed={res.elapsed_ms:.2f} ms"
        )


if __name__ == "__main__":
    _run_self_example()
