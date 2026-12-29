# amlgraph-rs

**Bank Payment Graph Analytics: Structuring Motifs, Personalized PageRank, Benford Forensics & Isolation Forest in Pure Base Rust**

`amlgraph-rs` is a zero-dependency Rust engine and CLI for bank anti-money laundering (AML) surveillance, forensic accounting, and network anomaly detection. It combines four core econometric and graph-forensic estimators inside a single deterministic IEEE-754 `f64` pipeline:

1. **Dual CSR/CSC Directed Weighted Multigraph** with canonical `(timestamp, neighbor, edge_id)` ordering and Neumaier-compensated vertex strengths.
2. **Exact $O(V + E)$ Structuring (Smurfing) Detection** near the $10,000 U.S. Bank Secrecy Act CTR threshold and **bounded-length elementary cycle / causal layering motif enumeration**.
3. **Multi-Threaded Sparse Power-Iteration PageRank & Personalized PageRank (PPR)** risk propagation with provable Banach $L_1$ error bounds.
4. **Benford's Law Forensic Suite** ($D_1$, $D_2$, $D_{12}$ Pearson $\chi^2$, Nigrini MAD, continuity-corrected $Z$-statistics, $G$-test, and Mantissa Arc Test) and **multi-threaded Liu–Ting–Zhou (2008) Isolation Forest** over a 16-feature Weber et al. (2019) account matrix.

---

## Why Pure Base Rust Matters

Empirical AML surveillance and regulatory replication workloads stress interpreted stacks in two places at once: sparse graph traversals (sliding time windows, causal DFS, edge-weighted transitions) break vectorization assumptions, while large Python/R/Stata runtimes inflate memory footprints and introduce supply-chain drift across dependency upgrades.

`amlgraph-rs` removes those failure modes by design:

- **Zero external dependencies:** `crates/amlgraph-core/Cargo.toml` has an empty `[dependencies]` table (`std` only, using `std::thread::scope` for multi-core parallelism). `crates/amlgraph-cli/Cargo.toml` depends solely on `amlgraph-core`—no `clap`, `serde`, `rand`, or `rayon`. RFC-4180 CSV I/O, RFC-8259 JSON serialization, CLI parsing, Lanczos log-gamma, incomplete gamma, `SplitMix64` + `Xoshiro256++`, and Bentley–Floyd subsampling are all implemented in base Rust.
- **Memory safety & no panics:** Both crates enforce `#![forbid(unsafe_code)]`, with zero `unwrap()`, `expect()`, `panic!()`, or `todo!()` in library and CLI source code. All fallible operations return `Result<T, AmlgraphError>`.
- **Deterministic IEEE-754 reproducibility:** Compensated Neumaier summation, Welford online moments ($ddof = 1$), fixed-block parallel reductions (`NORM_BLOCK_SIZE = 4096`), and independent per-tree PRNG streams yield bit-identical results across thread counts and reproducible outputs for audit and regulatory review.
- **Local-only verification:** Zero `.github/workflows/` files; all CI gates execute locally via [`scripts/verify.sh`](scripts/verify.sh).

---

## Live Measured Benchmarks

All figures below come verbatim from [`benchmarks/results.json`](benchmarks/results.json) (measured `2026-12-29T05:23:47Z`) and [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json). No numbers are extrapolated, estimated, or simulated.

**Scale workload (`scale.csv`):** $V = 100{,}000$ accounts, $E = 1{,}000{,}000$ directed payment edges, $T = 200$ Isolation Trees ($\psi = 256$, max depth $8$), $3$ timed runs (`warmup = 0`), median compute time. All engines ran identical tolerances (`damping = 0.85`, `tol = 1e-12`, `dangling = personalization`), structuring thresholds (`[$8,000, $10,000)`, `window = 86,400s`, `min_tx = 3`, `min_cp = 2`, `min_agg = $10,000`), and motif bounds ($L \in [2, 4]$, layering hops $k \in [3, 6]$).

**Measured engine versions:**
- **Rust:** `amlgraph` `--release` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`), `rustc 1.101.0`
- **Python:** `3.12.13` (`m4`) / `3.12.3` (`b3`), `numpy 2.6.0`, `scipy 1.18.1`, `pandas 3.1.2`, `scikit-learn 1.10.0`
- **R:** `R version 4.6.2 (2026-10-29)` (`m5`)
- **Stata:** `StataNow 19.5 SE` (`mm4`)

### 1. Same-Host Scale Benchmark (`scale.csv`: $V = 100{,}000, E = 1{,}000{,}000$, from `benchmarks/results.json`)

| Host | Engine | Threads | Cold Load (ms) | Median Compute (ms) | Cold Total (ms) | Throughput (edges/s) | Speedup vs Baseline (Compute / Cold Total) |
|---|---|---:|---:|---:|---:|---:|---|
| `m4` | **Rust (`amlgraph`)** | 10 | 113.13 | **177.03** | 287.41 | 5,648,820 | **10.99×** / 9.69× vs Python |
| `m4` | Python 3.12.13 | — | 854.09 | 1,946.42 | 2,786.13 | 513,763 | 1.00× (peak RSS: 1,179.53 MB) |
| `m5` | **Rust (`amlgraph`)** | 10 | 133.48 | **162.05** | 295.53 | 6,171,114 | **39.47×** / 22.28× vs R 4.6.2 |
| `m5` | R 4.6.2 | — | 189.00 | 6,396.00 | 6,585.00\* | 156,348 | 1.00× |
| `mm4` | **Rust (`amlgraph`)** | 10 | 268.20 | **322.01** | 556.02 | 3,105,457 | **50.51×** / 35.39× vs StataNow |
| `mm4` | StataNow 19.5 SE | — | 3,415.00 | 16,264.00 | 19,679.00\* | 61,485 | 1.00× (stage-sum compute: 15,664.00 ms; 48.64×) |
| `ms5` | **Rust (`amlgraph`)** | 18 | 114.05 | **102.14** | 221.15 | **9,790,284** | 3.15× vs `mm4` (peak fleet throughput) |

*\*For R and Stata, `Cold Total` reports `scale_load_ms + scale_ms_median` because the harness records load and median compute separately. In `benchmarks/results.json`, `rust_b3` and `rust_parity` are `null`; `python_b3` on `agentbox3` (AMD Ryzen 7 6800H, 16 threads, Linux) recorded `scale.csv` load `1,230.88 ms`, median compute `4,656.52 ms`, cold total `5,766.57 ms`, throughput `214,753 edges/s`, and peak RSS `825.66 MB`.*

### 2. Per-Stage Compute Breakdown on `scale.csv` (`benchmarks/results.json`, median ms)

| Stage | `m4` Rust | `m4` Python | `m4` Speedup | `m5` Rust | `m5` R 4.6.2 | `m5` Speedup | `mm4` Rust | `mm4` StataNow | `mm4` Speedup | `ms5` Rust (18T) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benford ($D_1, D_2, D_{12}$, Arc) | 4.03 | 79.50 | **19.75×** | 3.62 | 93.00 | **25.70×** | 6.24 | 425.00 | **68.10×** | 1.50 |
| Structuring ($O(V+E)$) | 1.33 | 4.93 | **3.69×** | 1.61 | 7.00 | **4.35×** | 2.63 | 30.00 | **11.42×** | 0.97 |
| Motifs (Cycles + Layering) | 43.75 | 793.38 | **18.14×** | 38.36 | 1,212.00 | **31.59×** | 83.34 | 5,871.00 | **70.45×** | 24.69 |
| PageRank (46 iters) | 29.65 | 65.60 | **2.21×** | 27.74 | 84.00 | **3.03×** | 57.57 | 1,276.00 | **22.16×** | 24.47 |
| PPR (55 iters) | 28.81 | 51.08 | **1.77×** | 27.38 | 78.00 | **2.85×** | 56.04 | 510.00 | **9.10×** | 22.90 |
| Features ($V \times 16$) | 3.29 | 338.51 | **102.95×** | 3.24 | 91.00 | **28.12×** | 5.23 | 1,283.00 | **245.28×** | 1.81 |
| iForest Fit ($T=200$) | 1.44 | 126.04 | **87.79×** | 1.29 | 188.00 | **145.84×** | 2.51 | 205.00 | **81.52×** | 0.74 |
| iForest Score ($N=100\text{k}$) | 65.14 | 483.23 | **7.42×** | 59.10 | 4,687.00 | **79.31×** | 108.80 | 6,064.00 | **55.73×** | 25.40 |
| **Total Compute (median)** | **177.03** | **1,946.42** | **10.99×** | **162.05** | **6,396.00** | **39.47×** | **322.01** | **15,664.00**† | **48.64×**† | **102.14** |

*†On `mm4`, StataNow's sum of median stage timings is `15,664.00 ms` (`48.64×` vs Rust `322.01 ms`), while its overall median across the 3 runs `[13026, 16264, 18393]` is `16,264.00 ms` (`50.51×`).*

### 3. Live Parity & Real-Data Run on `agentbox3` (`b3`, AMD Ryzen 7 6800H, from `benchmarks/parity_summary.json`)

| Dataset | Scale / Rows | Rust Compute (ms) | Python Compute (ms) | Speedup | Rust Peak RSS (MB) | Python Peak RSS (MB) | Memory Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| `parity.csv` | $V=2\text{k}, E=10\text{k}$ | **11.31** | 274.56 | **24.28×** | 94.23 | 167.85 | 1.78× less |
| `scale.csv` (3 runs) | $V=100\text{k}, E=1\text{M}$ | **347.34** | 4,656.52 | **13.41×** | 187.63 | 825.66 | **4.40× less** |
| `cms_open_payments_real.csv` | 20,000 payments | **10.30** | 274.44 | **26.64×** | 96.11 | 178.39 | 1.86× less |
| `fdic_call_reports_real.csv` | 20,000 bank-quarters | **10.63** | 353.71 | **33.27×** | 96.98 | 180.39 | 1.86× less |

### 4. Real Empirical Validation on U.S. Agency Datasets

Source extracts and record counts are documented in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md). Statistics below match `benchmarks/results.json` (`python_b3`, verified to $\le 9.44 \times 10^{-16}$ against Rust in `benchmarks/parity_summary.json`):

- **CMS Open Payments (PY 2025, $N = 20{,}000$, total volume $\$135{,}489{,}828.62$, 38 manufacturers $\to$ 1,590 recipients):**
  - $D_1$: $\chi^2 = 372.84$ ($p = 1.20 \times 10^{-75}$), $\mathrm{MAD} = 0.011542$ (**Acceptable conformity**).
  - $D_2$: $\chi^2 = 1{,}468.95$ ($p = 9.75 \times 10^{-311}$), $\mathrm{MAD} = 0.023464$ (**Nonconformity**).
  - $D_{12}$: $\chi^2 = 4{,}028.17$ ($p < 10^{-308}$), $\mathrm{MAD} = 0.003359$ (**Nonconformity**).
  - Mantissa Arc: $L_2 = 0.001278$ ($p = 7.91 \times 10^{-12}$), $\bar{m} = 0.4872$, $s_m^2 = 0.0855$, $\mathrm{OOM} = 6.56$.
  - Graph forensics: `7` fan-out structuring alerts near $\$10{,}000$, `0` fan-in alerts, `0` cycles and `0` layering chains (consistent with its strictly bipartite payer $\to$ payee topology).
- **FDIC Call Reports ($N = 20{,}000$ bank-quarters across 500 institutions, 2006–2026, `total_assets`):**
  - $D_1$: $\chi^2 = 163.27$ ($p = 3.32 \times 10^{-31}$), $\mathrm{MAD} = 0.008880$ (**Acceptable conformity**).
  - $D_2$: $\chi^2 = 12.07$ ($p = 0.2092$), $\mathrm{MAD} = 0.002136$ (**Close conformity**).
  - $D_{12}$: $\chi^2 = 302.91$ ($p = 4.07 \times 10^{-25}$), $\mathrm{MAD} = 0.001092$ (**Close conformity**).
  - Mantissa Arc: $L_2 = 0.003320$ ($p = 1.47 \times 10^{-29}$), $\bar{m} = 0.4848$, $s_m^2 = 0.0884$, $\mathrm{OOM} = 6.55$.
  - Empirical illustration of Nigrini's (2012) excess-power problem: at $N = 20{,}000$, Pearson $\chi^2$ rejects $D_1$ and $D_{12}$ strongly even when scale-invariant MAD falls squarely inside **Acceptable** and **Close** conformity.

---

## Mathematical Formulation & Implemented Estimators

Complete derivations, stability proofs, and edge-case semantics live in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 1. Dual CSR/CSC Directed Weighted Multigraph
Payment ledgers are stored as $G = (V, E, \mathrm{src}, \mathrm{dst}, w, t)$ with $w_e > 0$ finite and $t_e \in \mathbb{Z}$, indexed in both Compressed Sparse Row (outgoing) and Compressed Sparse Column (incoming) adjacency arrays alongside edge Structure-of-Arrays vectors. Every vertex slice is canonically sorted by $(t_e, \text{neighbor}(e), e)$, guaranteeing deterministic traversal and linear-time temporal scans. Out/in strengths $s^+(u) = \sum_{e \in \delta^+(u)} w_e$ and $s^-(v) = \sum_{e \in \delta^-(v)} w_e$ use Neumaier (1974) compensated summation.

### 2. Exact $O(V + E)$ Structuring (Smurfing) Detection
Under 31 U.S.C. §§ 5313, 5324 (CTR threshold $\tau_{\mathrm{CTR}} = \$10{,}000$), a rolling window $[t_a, t_b]$ with $t_b - t_a \le \Delta t$ triggers a fan-in alert at $v$ (or symmetrically fan-out at $u$) on band-qualifying edges $S = \{e : \tau_{\min} \le w_e < \tau_{\max}\}$ iff $|S| \ge m_{\min}$, distinct counterparties $k \ge k_{\min}$, and $\sum_{e \in S} w_e \ge \tau_{\mathrm{agg}}$. With threshold-proximity weight $\pi(e) = (w_e - \tau_{\min})/(\tau_{\max} - \tau_{\min})$, the composite intensity score is:

$$\sigma(S) = \left(\frac{W(S)}{\tau_{\mathrm{CTR}}}\right)\left(\frac{1}{2} + \frac{1}{2c}\sum_{e \in S}\pi(e)\right)\left(\frac{k}{c}\right)$$

Implemented with a two-pointer sweep, epoch-stamped $O(1)$ counterparty tracking (compact L1 map when $|S_{\text{band}}| < 32$), `i128` overflow-free timestamp deltas, and a zero-subtraction two-stack `SlidingNeumaierQueue`.

### 3. Bounded-Length Elementary Cycles & Temporal Layering Chains
- **Topological Simple Cycles (`CycleMode::TopologicalSimple`):** Minimum-root canonicalization $v_0 = \min_j v_j$ (Tiernan 1970; Johnson 1975) with epoch-stamped reverse-BFS distance pruning $d + 1 + b_{v_0}(w) \le L_{\max}$. Matches `networkx.simple_cycles(G, length_bound=L_max)` exactly.
- **Temporal Flow Cycles (`CycleMode::TemporalFlow`) & Layering Chains:** Causal monotonicity $t_{e_{j-1}} \le t_{e_j} \le t_{e_0} + \Delta t$ with hop-to-hop retention bounds $\alpha_{\min} \le w_{e_j}/w_{e_{j-1}} \le \alpha_{\max}$ and binary-search slicing (`partition_point`) over sorted CSR outgoing slices. Explicit `max_results` caps set `truncated = true` whenever reached.

### 4. Sparse Power-Iteration PageRank & Personalized PageRank (PPR)
With row-stochastic transition matrix $\mathbf{P}$ (`AmountWeighted`, `UnweightedMultigraph`, or `UnweightedSimple`), dangling indicator $\mathbf{a}$, damping $\alpha \in (0, 1)$, teleportation vector $\mathbf{v} \in \Delta^{n-1}$, and dangling redistribution $\mathbf{d} \in \{\mathbf{v}, \frac{1}{n}\mathbf{1}\}$:

$$\mathbf{r}^* = \alpha \mathbf{P}^\top \mathbf{r}^* + \alpha\left(\mathbf{a}^\top \mathbf{r}^*\right)\mathbf{d} + (1 - \alpha)\mathbf{v}$$

Because $\tilde{\mathbf{P}} = \mathbf{P} + \mathbf{a}\mathbf{d}^\top$ is row-stochastic, power iteration obeys Banach $L_1$ contraction:

$$\|\mathbf{r}^{(t+1)} - \mathbf{r}^*\|_1 \le \frac{\alpha}{1 - \alpha}\|\mathbf{r}^{(t+1)} - \mathbf{r}^{(t)}\|_1$$

At the default $\alpha = 0.85$ and tolerance $\varepsilon = 10^{-12}$, the guaranteed true error is $\le 5.67 \times 10^{-12} \ll 10^{-10}$. Pull-based CSC SpMV executes across `std::thread::scope` with fixed-block Neumaier reductions.

### 5. Benford's Law Forensic Suite (Nigrini 2012)
Exact decimal significand extraction produces theoretical expectations for first-digit ($D_1 \in \{1..9\}, \nu = 8$), second-digit ($D_2 \in \{0..9\}, \nu = 9$), and first-two-digits ($D_{12} \in \{10..99\}, \nu = 89$):

$$p_1(d) = \log_{10}\!\left(1 + \frac{1}{d}\right), \qquad p_2(d) = \sum_{k=1}^{9}\log_{10}\!\left(1 + \frac{1}{10k + d}\right), \qquad p_{12}(d) = \log_{10}\!\left(1 + \frac{1}{d}\right)$$

For empirical proportions $\hat{p}_d = O_d / N$ and expected counts $E_d = N p_d$, `amlgraph` computes Pearson $\chi^2 = \sum_d (O_d - E_d)^2 / E_d$, $G = 2\sum_{O_d>0} O_d \ln(O_d / E_d)$, Nigrini $\mathrm{MAD} = \frac{1}{K}\sum_d |\hat{p}_d - p_d|$ (classified per Nigrini 2012, Table 7.1), continuity-corrected digit $Z_d$, and the Mantissa Arc Test $L_2 = \bar{C}^2 + \bar{S}^2$ with $p_{\mathrm{arc}} = \exp(-N L_2)$. Exact p-values use Lanczos $\ln \Gamma(z)$, series/Lentz continued-fraction regularized incomplete gamma $Q(\nu/2, \chi^2/2)$, and $\mathrm{erfc}(|Z_d|/\sqrt{2})$.

### 6. Multi-Threaded Isolation Forest & 16-Feature Account Matrix
Following Liu, Ting & Zhou (2008, Eq. 1–2), each tree draws $\psi = \min(\psi_{\text{cfg}}, N)$ rows via Bentley–Floyd $O(\psi)$ subsampling without replacement using an independent `Xoshiro256++` stream and splits with a strict IEEE-754 partition guard (`min_v < split <= max_v`). Path lengths adjust unsuccessful leaves via:

$$c(n) = 2H(n - 1) - \frac{2(n - 1)}{n} \quad (n > 2), \qquad s(\mathbf{x}, \psi) = 2^{-\frac{E[h(\mathbf{x})]}{c(\psi)}}$$

Both `HarmonicMode::EulerMascheroni` (default, matching Liu et al. 2008 and scikit-learn) and `HarmonicMode::ExactHarmonic` are supported. `AccountFeatureBuilder` constructs the $V \times 16$ account matrix (degrees, compensated volumes, net flow imbalance, counterparty concentration, Welford amount moments, structuring counts/intensity, cycle/layering participation, $\log_{10}$ PageRank, and $\log_{10}$ PPR risk) following the graph-forensic paradigm of Weber et al. (2019).

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

The release binary is produced at `target/release/amlgraph`.

### CLI Usage

```bash
# Self-contained synthetic AML bank payment showcase
./target/release/amlgraph demo --threads 8

# Full estimator suite on a transaction graph, CMS Open Payments, or FDIC CSV
./target/release/amlgraph estimate \
  --input benchmarks/data/parity.csv \
  --seeds ACC_000001:1.0 \
  --threads 8 \
  --output out.json

# Exact untruncated parity verification output
./target/release/amlgraph parity \
  --input benchmarks/data/parity.csv \
  --output parity_rust.json

# Cold + warm end-to-end timing benchmark (or pass --input synthetic)
./target/release/amlgraph bench \
  --input benchmarks/data/scale.csv \
  --runs 3 \
  --warmup 0 \
  --threads 8
```

Specialized subcommands are also exposed: `benford`, `structuring`, `motifs`, `pagerank`, `ppr`, `iforest`, `pipeline`, and `version`. Run `./target/release/amlgraph help` for full flag documentation.

### Rust Library API (`amlgraph-core`)

```rust
use amlgraph_core::{
    AccountFeatureBuilder, BenfordAnalyzer, BenfordConfig, CycleConfig,
    FeaturePipelineConfig, GraphBuildOptions, IForestConfig, IsolationForest,
    MotifDetector, PageRankConfig, PageRankSolver, StructuringConfig,
    StructuringDetector, TransactionGraphBuilder,
};

fn main() -> amlgraph_core::Result<()> {
    let mut builder = TransactionGraphBuilder::with_options(GraphBuildOptions::default());
    builder.add_transaction("MULE_A", "HUB", 9_850.0, 1_735_689_600)?;
    builder.add_transaction("MULE_B", "HUB", 9_720.0, 1_735_693_200)?;
    builder.add_transaction("MULE_C", "HUB", 9_910.0, 1_735_696_800)?;
    builder.add_transaction("HUB", "SHELL", 28_500.0, 1_735_700_400)?;
    builder.add_transaction("SHELL", "MULE_A", 27_900.0, 1_735_704_000)?;
    let graph = builder.build()?;

    let structuring = StructuringDetector::detect(&graph, &StructuringConfig::default())?;
    let cycles = MotifDetector::detect_cycles(&graph, &CycleConfig::default())?;
    let pr = PageRankSolver::pagerank(&graph, &PageRankConfig::default())?;
    let ppr = PageRankSolver::personalized_pagerank_by_accounts(
        &graph,
        &[("HUB", 1.0)],
        &PageRankConfig::default(),
    )?;
    let benford = BenfordAnalyzer::analyze_suite(graph.all_amounts(), &BenfordConfig::default())?;

    let features = AccountFeatureBuilder::build_feature_matrix(
        &graph,
        &[],
        &FeaturePipelineConfig::default(),
    )?;
    let forest = IsolationForest::fit(&features, IForestConfig::default())?;
    let anomalies = forest.score_matrix(&features)?;

    println!(
        "fan_in={} cycles={} pr_iters={} ppr_iters={} d1_mad={:.6} top_anomaly={:?}",
        structuring.fan_in_alerts.len(),
        cycles.total_cycles,
        pr.iterations,
        ppr.iterations,
        benford.first_digit.mad,
        anomalies.top_k(1),
    );
    Ok(())
}
```

---

## Foreign-Language Wrappers (Python, R & Stata)

Zero-extra-crate wrappers in [`wrappers/`](wrappers/) call the compiled `amlgraph` binary directly via automatic temporary CSV/JSON marshaling (or zero-copy file paths) so Economics and Finance researchers can run the pure-Rust engine from Python, R, or Stata without FFI toolchains or extra package installs. All three wrappers resolve the binary automatically from an explicit `binary` argument, `AMLGRAPH_BIN`, `CARGO_TARGET_DIR/{release,debug}/amlgraph`, workspace `target/{release,debug}/amlgraph`, or `PATH`.

### Python ([`wrappers/python/amlgraph_py.py`](wrappers/python/amlgraph_py.py))

Requires only the Python standard library and `numpy` (`pandas` DataFrames are supported via duck typing without importing `pandas`). Exposes `estimate`, `benford`, `structuring`, `motifs`, `pagerank`, `ppr`, `iforest`, `pipeline`, `version`, and `AmlGraphClient`, returning typed dataclasses with `np.ndarray` score vectors.

```python
import sys
sys.path.insert(0, "wrappers/python")
import numpy as np
import amlgraph_py as ag

# Full estimator suite on a CSV path, pandas DataFrame, or dict of columns
est = ag.estimate("benchmarks/data/parity.csv", trees=200, threads=8, full_vectors=True)
print(est.benford.first_digit.mad, est.structuring.fan_in_count, est.motifs.topological_total_cycles)
pr_scores: np.ndarray = est.pagerank.scores      # shape (V,), float64
anom_scores: np.ndarray = est.iforest.scores     # shape (V,), float64

# Direct Isolation Forest on any 2D NumPy feature matrix (original row order preserved)
X = np.random.default_rng(7).normal(size=(500, 4))
ifr = ag.iforest(X, trees=200, subsample=256, seed=42)
flagged_mask: np.ndarray = ifr.flagged           # shape (500,), bool
```

Run the embedded doctest suite and example:

```bash
PYTHONPATH=wrappers/python python3 -m doctest -v wrappers/python/amlgraph_py.py
python3 wrappers/python/amlgraph_py.py
```

### R ([`wrappers/r/amlgraph.R`](wrappers/r/amlgraph.R))

Marshals `data.frame`, `data.table`, `matrix`, and numeric vector inputs via `data.table::fwrite` (or accepts a CSV path directly) and returns tidy R lists and `data.frame`s (`amlgraph_estimate` / `amlgraph`, `amlgraph_benford`, `amlgraph_structuring`, `amlgraph_motifs`, `amlgraph_pagerank`, `amlgraph_ppr`, `amlgraph_iforest`, `amlgraph_pipeline`). Uses `jsonlite::fromJSON` when available and falls back to an embedded base-R RFC-8259 parser otherwise.

```r
source("wrappers/r/amlgraph.R")

# Full AML suite returning tidy data.frames + unified account-level table
est <- amlgraph_estimate("benchmarks/data/parity.csv", trees = 200L, threads = 8L, full_vectors = TRUE)
print(est)
head(est$accounts)        # account, vertex, pagerank, ppr, anomaly_score, flagged
est$benford$summary       # D1, D2, D12 chi2, p-value, MAD, conformity

# In-memory data.table / matrix scoring (row-aligned for regression merge)
dt <- data.table::fread("benchmarks/data/parity.csv")
pr <- amlgraph_pagerank(dt, damping = 0.85)
ifr <- amlgraph_iforest(matrix(rnorm(400), ncol = 4), trees = 200L, seed = 42)
```

### Stata ([`wrappers/stata/amlgraph.ado`](wrappers/stata/amlgraph.ado))

Pure built-in Stata 16+ / Mata `.ado` command (zero SSC packages). Marshals active dataset variables via `export delimited` to a temporary CSV (or reads an existing CSV via `using()`), invokes `amlgraph` through `shell`, parses RFC-8259 JSON in Mata, and stores scalars, macros, and top-score matrices in **both** `e()` and `r()` (plus optional `generate(varname)` for row-level Isolation Forest scores).

```stata
adopath ++ "wrappers/stata"

* 1. Zero-copy full AML suite directly on a CSV file
amlgraph, using("benchmarks/data/parity.csv") trees(200) threads(8)
display "D1 MAD = " e(benford_d1_mad) " | fan-in = " r(fan_in_count) " | cycles = " e(total_cycles)

* 2. Active Stata dataset subcommands (Benford, PageRank, PPR, Structuring, Motifs)
import delimited "benchmarks/data/parity.csv", clear varnames(1)
amlgraph amount, subcmd(benford)
amlgraph src dst amount timestamp, subcmd(pagerank) damping(0.85) top(10)
matrix list e(top_scores)

* 3. Isolation Forest writing anomaly scores back into a new Stata variable
amlgraph total_assets total_deposits total_equity, subcmd(iforest) trees(200) generate(anom_score)
```

---

## Numerical Parity & Local Verification

Parity targets: $\le 10^{-10}$ on PageRank/PPR, exact integer parity on structuring and motif counts, and $\le 10^{-10}$ on Benford $\chi^2$/MAD.

| Comparison | Dataset | PR `max_abs_diff` (iters) | PPR `max_abs_diff` (iters) | Benford `max_abs_diff` | Structuring `(in, out)` | Motifs `(topo, temp, lay)` | iForest `c(psi)` diff |
|---|---|---|---|---|---|---|---|
| Rust vs Python (`parity_summary.json`) | `parity.csv` | `1.30e-18` (63/63) | `6.94e-18` (74/74) | `2.55e-15` ($\chi^2$, MAD: `0.0`) | Exact `(2, 2)` | Exact `(196, 2, 5)` | `0.0` (Spearman `0.9847`) |
| Rust vs Python (`parity_summary.json`) | `scale.csv` (top-20 PR/PPR) | `4.07e-20` (46/46) | `6.94e-18` (55/55) | `4.88e-15` ($\chi^2$, MAD: `0.0`) | Exact `(3, 4)` | Exact `(2991, skipped, 14)` | `0.0` |
| R 4.6.2 vs Python (`results.json`) | `parity.csv` | `1.30e-18` (63/63) | `9.71e-17` (74/74) | `2.03e-13` | Exact `(2, 2)` | Exact `(196, 2, 5)` | `0.0` |
| R 4.6.2 vs Rust/Py (`results.json`) | `scale.csv` (top-20 PR/PPR) | `1.00e-18` (46/46) | `7.63e-16` (55/55) | `0.0` vs Rust (`d1_chi2`, `d1_mad`, `d12_mad`) | Exact `(3, 4)` | Exact `(2991, —, 14)` | `0.0` |
| StataNow 19.5 SE vs Py (`results.json`) | `parity.csv` | `1.30e-18` (63/63) | `1.39e-17` (74/74) | `2.82e-12` | Exact `(2, 2)` | Exact `(196, 2, 5)` | `0.0` |
| StataNow 19.5 SE vs Rust/Py (`results.json`) | `scale.csv` (top-20 PR/PPR) | `4.07e-20` (46/46) | `1.39e-17` (55/55) | `2.01e-13` (`d1_chi2`), `6.18e-18` (`d1_mad`) vs Rust | Exact `(3, 4)` | Exact `(2991, —, 14)` | `0.0` |

*Exact `counts_by_length` on `parity.csv` topological cycles: `{2: 7, 3: 33, 4: 156}`; on `scale.csv`: `{2: 48, 3: 366, 4: 2577}`. Note that R and Stata agree with Python on Benford $\chi^2$/MAD to $\le 10^{-12}$ (their slightly larger `max_abs_diff` values of `2.03e-13` and `2.82e-12` occur in $G$-test / tail $p$-values from library `pchisq`/`chi2tail` implementations).*

### Run Local CI Gate

```bash
bash scripts/verify.sh
```

`scripts/verify.sh` runs four mandatory gates:
1. `[1/4]` Confirms zero `.github/workflows` files exist.
2. `[2/4]` `cargo fmt --all -- --check`
3. `[3/4]` `cargo clippy --workspace --all-targets -- -D warnings`
4. `[4/4]` `cargo test --workspace --release` (**57 tests** covering core rigor, numerical edge cases, integration parity, and CLI commands).

Full adversarial audit findings (7 concrete fixes across subnormal `l2_norm`, small-$x$ `chi2_inv_cdf`, upper-tail `normal_inv_cdf`, CLI config wiring, and benchmark guards) are recorded in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md).

---

## Honest Limitations & Engineering Notes

- **Where Rust wins largest—and where the gap narrows:** Rust delivers its largest gains on pure graph traversal, 16-feature extraction (`28×`–`245×`), Isolation Forest fitting (`82×`–`146×`), Benford digit extraction (`20×`–`68×`), and bounded-length motif DFS (`18×`–`70×`—notably while enumerating full vertex lists, whereas the Python/R/Stata baselines use specialized $L \le 4$ matrix-trace count shortcuts). On sparse PageRank and PPR, Python (`scipy.sparse`) and R (`Matrix`) delegate to compiled C/C++ CSR SpMV loops, narrowing the compute speedup to `1.77×`–`3.03×` (while Rust still runs `9.10×`–`22.16×` faster than StataNow Mata and uses `4.40×` less peak RSS than Python on `b3`).
- **I/O dominance & multi-core scaling:** Scaling from 10 threads (`m5`, `162.05 ms` compute) to 18 threads (`ms5`, `102.14 ms` compute) reduces compute below single-threaded CSV ingestion (`114.05 ms`, or **51.6%** of cold total time at $E = 10^6$). For interactive or multi-query workflows on the same ledger, load `TransactionGraph` and `PreparedPageRankGraph` once and reuse them in memory.
- **Combinatorial explosion on dense hubs:** Bounded-length cycle and layering enumeration can grow exponentially on dense super-hubs. Always configure `max_results` / `max_chains` and inspect the `truncated` flag before interpreting output counts as global totals.
- **Cross-engine Isolation Forest parity:** Because Rust (`Xoshiro256++`), scikit-learn (Mersenne Twister), R, and Stata use distinct PRNGs, cross-engine parity is verified on exact $c(\psi)$ (`0.0` diff), output shape, mean score proximity, and rank agreement (Spearman $\rho = 0.9847$ on `parity.csv`, $0.9521$ on `cms_open_payments_real.csv`), not bit-for-bit identical random trees.
- **Memory footprint:** Maintaining dual CSR + CSC indices plus edge SoA vectors trades extra adjacency memory for race-free pull/push traversal; at $V = 100{,}000, E = 1{,}000{,}000$, measured peak RSS on `b3` is `187.63 MB` (vs `825.66 MB` in Python).

---

## Academic & Regulatory References

1. **Nigrini, M. J. (2012).** *Benford's Law: Applications for Forensic Accounting, Auditing, and Fraud Detection*. John Wiley & Sons, Hoboken, NJ.
2. **Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008).** Isolation Forest. *Proceedings of the 2008 Eighth IEEE International Conference on Data Mining (ICDM)*, pp. 413–422.
3. **Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2012).** Isolation-Based Anomaly Detection. *ACM Transactions on Knowledge Discovery from Data (TKDD)*, 6(1), Article 3.
4. **Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019).** Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics. *KDD Workshop on Anomaly Detection in Finance (ADF 2019)*, arXiv:1908.02591.
5. **Page, L., Brin, S., Motwani, R., & Winograd, T. (1999).** The PageRank Citation Ranking: Bringing Order to the Web. *Stanford InfoLab Technical Report 1999-66*.
6. **Haveliwala, T. H. (2002).** Topic-Sensitive PageRank. *Proceedings of the 11th International Conference on World Wide Web (WWW)*, pp. 517–526.
7. **Johnson, D. B. (1975).** Finding All the Elementary Circuits of a Directed Graph. *SIAM Journal on Computing*, 4(1), 77–84.
8. **Hill, T. P. (1995).** A Statistical Derivation of the Significant-Digit Law. *Statistical Science*, 10(4), 354–363.
9. **Neumaier, A. (1974).** Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen. *ZAMM*, 54(1), 39–51.
10. **Welford, B. P. (1962).** Note on a Method for Calculating Corrected Sums of Squares and Products. *Technometrics*, 4(3), 419–420.
11. **Blackman, D., & Vigna, S. (2021).** Scrambled Linear Pseudorandom Number Generators. *ACM TOMS*, 47(4), Article 36.
12. **Bank Secrecy Act / FinCEN:** 31 U.S.C. § 5313, 31 U.S.C. § 5324, and 31 C.F.R. § 1010.311.

---

## Repository Structure

```text
amlgraph-rs/
├── Cargo.toml                 # Workspace root (opt-level=3, fat LTO, codegen-units=1)
├── crates/
│   ├── amlgraph-core/         # Pure base Rust core library ([dependencies] empty)
│   └── amlgraph-cli/          # Zero-dependency CLI binary (depends only on amlgraph-core)
├── wrappers/
│   ├── python/amlgraph_py.py  # Python + NumPy wrapper with automatic CSV/JSON marshaling
│   ├── r/amlgraph.R           # R + data.table::fwrite wrapper returning tidy lists/data.frames
│   └── stata/amlgraph.ado     # Stata + Mata .ado wrapper populating e() and r() results
├── benchmarks/                # Cross-engine scripts, results.json, parity_summary.json
├── docs/
│   ├── MATH_SPEC.md           # Full equations, stability proofs & references
│   ├── AUDIT_REPORT.md        # Adversarial numerical & fairness audit report
│   └── DATA_PROVENANCE.md     # Agency sources & row counts (CMS, FDIC)
├── scripts/verify.sh          # Local-only 4-gate CI verification script
└── LICENSE                    # MIT License
```

## License

MIT License — see [`LICENSE`](LICENSE).
