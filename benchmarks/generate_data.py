#!/usr/bin/env python3
"""Deterministic synthetic dataset generator for amlgraph-rs benchmarks and parity tests.

Generates two CSV datasets in benchmarks/data/ (gitignored via .gitignore):
  - parity.csv: V=2,000 accounts, E=10,000 directed timestamped payments
  - scale.csv:  V=100,000 accounts, E=1,000,000 directed timestamped payments

Also records ground-truth planted AML motifs and discovers real public empirical
fleet datasets in $REAL_DATA_DIR (CMS Open Payments, FDIC Call Reports) into
benchmarks/data/metadata.json.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

BASE_TS = 1_735_689_600  # 2025-01-01T00:00:00Z
HORIZON_SECONDS = 30 * 86_400
DEFAULT_SEED = 42


def planted_edges(num_vertices: int) -> tuple[list[tuple[int, int, float, int]], dict[str, object]]:
    """Construct canonical planted AML motifs with exact ground truth."""
    if num_vertices < 40:
        raise ValueError("num_vertices must be >= 40 to host all planted AML motifs")

    edges: list[tuple[int, int, float, int]] = []

    # 1. Two Fan-In smurfing hubs (vertices 0, 1; 5 distinct mules each within 12h).
    for hub in range(2):
        for k in range(5):
            mule = 10 + hub * 6 + k
            amt = 9_200.0 + 150.0 * k + 25.0 * hub
            ts = BASE_TS + 3_600 * k + 600 * hub
            edges.append((mule, hub, amt, ts))

    # 2. Two Fan-Out smurfing hubs (vertices 2, 3; 5 distinct recipients each within 10h).
    for hub in range(2, 4):
        for k in range(5):
            rec = 22 + (hub - 2) * 6 + k
            amt = 9_100.0 + 160.0 * k
            ts = BASE_TS + 86_400 + 3_000 * k
            edges.append((hub, rec, amt, ts))

    # 3. Wash-trading elementary cycles: 3-cycle (4->5->6->4) and 4-cycle (7->8->9->4->7).
    cycle_ts = BASE_TS + 172_800
    edges.extend(
        [
            (4, 5, 25_000.00, cycle_ts + 0),
            (5, 6, 24_250.00, cycle_ts + 1_200),
            (6, 4, 23_500.00, cycle_ts + 2_400),
            (7, 8, 30_000.00, cycle_ts + 3_600),
            (8, 9, 29_100.00, cycle_ts + 4_800),
            (9, 4, 28_200.00, cycle_ts + 6_000),
            (4, 7, 27_350.00, cycle_ts + 7_200),
        ]
    )

    # 4. 4-hop temporal pass-through layering chain (34->35->36->37->38).
    lay_ts = BASE_TS + 259_200
    edges.extend(
        [
            (34, 35, 50_000.00, lay_ts + 0),
            (35, 36, 48_000.00, lay_ts + 1_800),
            (36, 37, 46_080.00, lay_ts + 3_600),
            (37, 38, 44_236.80, lay_ts + 5_400),
        ]
    )

    ground_truth = {
        "fan_in_hubs": [0, 1],
        "fan_out_hubs": [2, 3],
        "cycle_3": [4, 5, 6],
        "cycle_4": [7, 8, 9, 4],
        "layering_chain_4hop": [34, 35, 36, 37, 38],
        "planted_edge_count": len(edges),
    }
    return edges, ground_truth


def write_graph_csv(
    out_path: Path,
    num_vertices: int,
    num_edges: int,
    seed: int,
    id_width: int,
) -> dict[str, object]:
    """Deterministically generate and stream a payment graph CSV in src,dst,amount,timestamp schema."""
    rng = np.random.default_rng(seed)
    planted, ground_truth = planted_edges(num_vertices)
    remaining = num_edges - len(planted)
    if remaining < 0:
        raise ValueError(f"num_edges ({num_edges}) must be >= planted count ({len(planted)})")

    p_src = np.array([e[0] for e in planted], dtype=np.int64)
    p_dst = np.array([e[1] for e in planted], dtype=np.int64)
    p_amt = np.array([e[2] for e in planted], dtype=np.float64)
    p_ts = np.array([e[3] for e in planted], dtype=np.int64)

    bg_src = rng.integers(0, num_vertices, size=remaining, dtype=np.int64)
    bg_dst = rng.integers(0, num_vertices, size=remaining, dtype=np.int64)
    # Eliminate self-loops deterministically for clean cycle/PageRank parity across all engines.
    self_loop_mask = bg_dst == bg_src
    if np.any(self_loop_mask):
        bg_dst[self_loop_mask] = (bg_dst[self_loop_mask] + 1) % num_vertices

    # Log-uniform over [$10, $100,000) rounded to exact cents -> Benford-conforming background.
    bg_amt = np.round(10.0 ** rng.uniform(1.0, 5.0, size=remaining), 2)
    bg_ts = BASE_TS + rng.integers(0, HORIZON_SECONDS, size=remaining, dtype=np.int64)

    all_src = np.concatenate([p_src, bg_src])
    all_dst = np.concatenate([p_dst, bg_dst])
    all_amt = np.concatenate([p_amt, bg_amt])
    all_ts = np.concatenate([p_ts, bg_ts])

    fmt_acct = [f"acct_{i:0{id_width}d}" for i in range(num_vertices)]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Chunked buffered write keeps peak Python RAM low even for 1M+ rows.
    chunk_size = 50_000
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("src,dst,amount,timestamp\n")
        for start in range(0, num_edges, chunk_size):
            end = min(start + chunk_size, num_edges)
            lines = [
                f"{fmt_acct[int(s)]},{fmt_acct[int(d)]},{a:.2f},{int(t)}\n"
                for s, d, a, t in zip(
                    all_src[start:end],
                    all_dst[start:end],
                    all_amt[start:end],
                    all_ts[start:end],
                )
            ]
            fh.writelines(lines)

    seen_vertices = np.unique(np.concatenate([all_src, all_dst]))
    out_deg = np.bincount(all_src, minlength=num_vertices)
    dangling_seen = int(np.sum(out_deg[seen_vertices] == 0))

    seed_accounts = [f"{fmt_acct[0]}:1.0", f"{fmt_acct[1]}:1.0"]
    return {
        "file": str(out_path),
        "bytes": out_path.stat().st_size,
        "seed": seed,
        "target_vertices": num_vertices,
        "realized_vertices": int(seen_vertices.size),
        "num_edges": int(num_edges),
        "dangling_vertices": dangling_seen,
        "self_loops": 0,
        "total_volume": float(np.sum(all_amt)),
        "min_amount": float(np.min(all_amt)),
        "max_amount": float(np.max(all_amt)),
        "min_timestamp": int(np.min(all_ts)),
        "max_timestamp": int(np.max(all_ts)),
        "canonical_ppr_seeds": ",".join(seed_accounts),
        "ground_truth": ground_truth,
    }


def discover_real_datasets() -> dict[str, object]:
    """Inspect $REAL_DATA_DIR for the primary empirical banking/Benford datasets."""
    real_dir_raw = os.environ.get("REAL_DATA_DIR", "")
    info: dict[str, object] = {"real_data_dir": real_dir_raw, "files": {}}
    if not real_dir_raw:
        return info
    real_dir = Path(real_dir_raw)
    if not real_dir.is_dir():
        return info
    for name in ("cms_open_payments_real.csv", "fdic_call_reports_real.csv"):
        p = real_dir / name
        if p.is_file():
            with p.open("r", encoding="utf-8") as fh:
                row_count = max(sum(1 for _ in fh) - 1, 0)
            info["files"][name] = {
                "path": str(p),
                "bytes": p.stat().st_size,
                "rows": row_count,
            }
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic parity and scale CSVs for amlgraph-rs.")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--parity-vertices", type=int, default=2_000)
    parser.add_argument("--parity-edges", type=int, default=10_000)
    parser.add_argument("--scale-vertices", type=int, default=100_000)
    parser.add_argument("--scale-edges", type=int, default=1_000_000)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    parity_meta = write_graph_csv(
        out_path=out_dir / "parity.csv",
        num_vertices=args.parity_vertices,
        num_edges=args.parity_edges,
        seed=args.seed,
        id_width=4,
    )
    scale_meta = write_graph_csv(
        out_path=out_dir / "scale.csv",
        num_vertices=args.scale_vertices,
        num_edges=args.scale_edges,
        seed=args.seed + 1000,
        id_width=5,
    )

    metadata = {
        "generator": "benchmarks/generate_data.py",
        "base_seed": args.seed,
        "parity": parity_meta,
        "scale": scale_meta,
        "real_empirical_datasets": discover_real_datasets(),
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
