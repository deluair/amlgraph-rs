# amlgraph-rs

**Bank Payment Graph Analytics: Structuring Motifs, Personalized PageRank, Benford Forensics & Isolation Forest in Pure Base Rust**

`amlgraph-rs` is a zero-dependency Rust engine and CLI for quantitative anti-money laundering (AML) surveillance, forensic accounting, and network anomaly detection. It implements four coupled graph-econometric and statistical-forensic pipelines in deterministic IEEE-754 `f64` arithmetic:

1. **Dual CSR/CSC Directed Weighted Multigraph** with canonical `(timestamp, neighbor, edge_id)` slice ordering and Neumaier-compensated vertex strengths.
2. **Exact $O(V + E)$ Structuring (Smurfing) Detection** near the $\$10{,}000$ U.S. Bank Secrecy Act CTR threshold and **bounded-length elementary cycle / causal layering motif enumeration**.
3. **Multi-Threaded Sparse Power-Iteration PageRank & Personalized PageRank (PPR)** risk propagation with provable Banach $L_1$ contraction bounds.
4. **Benford's Law Forensic Suite** ($D_1$, $D_2$, $D_{12}$ Pearson $\chi^2$, Nigrini MAD, continuity-corrected $Z$-statistics, $G$-test, and Mantissa Arc Test) and **multi-threaded Liu–Ting–Zhou (2008) Isolation Forest** over a 16-feature Weber et al. (2019) account representation.

---

## Why Pure Base Rust Matters for Quantitative Forensics

Financial surveillance and regulatory replication workloads hit a structural bottleneck in interpreted statistical stacks:

- **Irregular graph traversals break vectorization.** Rolling time-window structuring sweeps, causal pass-through DFS, and flow-retention filtering are pointer- and branch-heavy; in R, Stata, or pure Python they degrade into interpreted loops or high-overhead object graphs, while sparse PageRank and high-dimensional tree scoring inflate peak RSS across large ledgers.
- **Zero external crates eliminate supply-chain and ABI drift.** `crates/amlgraph-core/Cargo.toml` has an empty `[dependencies]` section (`std` only, using `std::thread::scope` for multi-core parallelism). `crates/amlgraph-cli/Cargo.toml` depends solely on `amlgraph-core`—no `clap`, `serde`, `rand`, or `rayon`. RFC-4180 CSV I/O, RFC-8259 JSON serialization, CLI parsing, Lanczos $\ln\Gamma(z)$, series/continued-fraction incomplete gamma, `SplitMix64` + `Xoshiro256++`, and Bentley–Floyd $O(\psi)$ subsampling are all self-contained in base Rust.
- **Memory safety and deterministic auditability.** Both crates enforce `#![forbid(unsafe_code)]` with zero `unwrap()`, `expect()`, `panic!()`, or `todo!()` in library or CLI source code; every fallible operation returns `Result<T, AmlgraphError>`. Fixed-block reductions (`NORM_BLOCK_SIZE = 4096`), Neumaier compensated summation, and per-tree PRNG streams keep outputs bit-identical across thread counts.
- **100% local CI verification.** Zero `.github/workflows/` files; all formatting, lint, and release test gates execute locally via [`scripts/verify.sh`](scripts/verify.sh).

---

## Live Measured Benchmarks

All figures in Tables 1–4 are taken verbatim from [`benchmarks/results.json`](benchmarks/results.json) (`measured_at_utc = 2026-12-29T17:39:04Z`, `primary_host = b3`, `host_info = null`). No numbers are interpolated or extrapolated. Where `benchmarks/results.json` leaves a field `null` or unrecorded (`rust_b3`, `rust_parity`, `edges_per_sec` / `peak_rss_mb` on R and Stata, and `temporal_cycles` on `scale.csv`), that omission is reported explicitly. Table 5 reports the separate live `b3` Rust-vs-Python parity and peak-RSS measurement recorded in [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json).

**Benchmark Configuration (`scale.csv`):** $V = 100{,}000$ accounts, $E = 1{,}000{,}000$ directed payment edges, $T = 200$ Isolation Trees ($\psi = 256$, max depth $8$), `runs = 3`, `warmup = 0`, median compute time. All engines run identical tolerances (`damping = 0.85`, `tol = 1e-12`, `dangling = personalization`), structuring parameters (`[$8,000, $10,000)`, `window = 86,400s`, `min_tx = 3`, `min_cp = 2`, `min_agg = $10,000`), and motif bounds ($L \in [2, 4]$ topological cycles, $k \in [3, 6]$ layering hops; `temporal_cycles` skipped on `scale.csv`).

**Recorded Engine Versions (`benchmarks/results.json`):**
- **Rust:** `amlgraph` `--release` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`; local host compiler `rustc 1.101.0 (4fe83d837 2026-12-22)`)
- **Python:** `3.12.13` (`python_m4`) and `3.12.3` (`python_b3`), `numpy 2.6.0`, `scipy 1.18.1`, `pandas 3.1.2`, `scikit-learn 1.10.0`
- **R:** `R version 4.6.2 (2026-10-29)` (`r_m5`)
- **Stata:** `StataNow 19.5 SE` (`stata_mm4`)

### Table 1: Same-Host Scale Benchmark (`scale.csv`: $V = 100{,}000, E = 1{,}000{,}000$, from `benchmarks/results.json`)

| Host | Engine Key | Threads | Cold Load (ms) | Median Compute (ms) | Cold Total (ms) | Throughput (edges/s) | Compute Speedup vs Host Baseline |
|---|---|---:|---:|---:|---:|---:|---:|
| `m4` | `rust_m4` | 10 | 126.33 | **80.62** | 208.03 | 12,403,107 | **24.77×** (`13.86×` cold total) |
| `m4` | `python_m4` | — | 887.58 | 1,996.82 | 2,884.31 | 500,797 | 1.00× (peak RSS: 1,179.58 MB) |
| `m5` | `rust_m5` | 10 | 123.74 | **85.84** | 209.60 | 11,649,287 | **73.94×** (`31.21×` load+median) |
| `m5` | `r_m5` | — | 194.00 | 6,347.00 | 6,541.00\* | — | 1.00× |
| `mm4` | `rust_mm4` | 10 | 150.77 | **119.86** | 281.34 | 8,342,754 | **89.28×** (`48.60×` load+median) |
| `mm4` | `stata_mm4` | — | 2,971.00 | 10,702.00 | 13,673.00\* | — | 1.00× (stage sum: 10,319.00 ms; `86.09×`) |
| `ms5` | `rust_ms5` | 18 | 143.18 | **64.32** | 208.16 | **15,548,321** | — (peak fleet compute throughput) |
| `b3` | `rust_b3` | — | — | `null` | — | — | Not populated in `results.json` |
| `b3` | `python_b3` | — | 1,235.46 | 4,265.70 | 5,493.23 | 234,428 | — (peak RSS: 847.07 MB) |

*\*For `r_m5` and `stata_mm4`, `results.json` records `scale_load_ms` (`194.00 ms`, `2,971.00 ms`) and `scale_ms_median` (`6,347.00 ms` across `[6706, 6336, 6347]`; `10,702.00 ms` across `[10691, 10702, 10756]`) separately; `Cold Total` shows their sum. `rust_b3` and `rust_parity` are `null` in `benchmarks/results.json` (see Table 5 for the live `b3` Rust-vs-Python run in `benchmarks/parity_summary.json`).*

**Measured Rust Multi-Core Scaling (`threads_scaling` in `benchmarks/results.json`):**
- `rust_m4`: `387.31 ms` (1 thread) $\to$ `80.62 ms` (10 threads) = **4.80×**
- `rust_m5`: `334.09 ms` (1 thread) $\to$ `85.84 ms` (10 threads) = **3.89×**
- `rust_mm4`: `399.13 ms` (1 thread) $\to$ `119.86 ms` (10 threads) = **3.33×**
- `rust_ms5`: `358.55 ms` (1 thread) $\to$ `64.32 ms` (18 threads) = **5.57×**

### Table 2: Per-Stage Compute Breakdown on `scale.csv` (`benchmarks/results.json`, median ms)

| Stage | `m4` Rust | `m4` Python | `m4` Speedup | `m5` Rust | `m5` R 4.6.2 | `m5` Speedup | `mm4` Rust | `mm4` StataNow | `mm4` Speedup | `ms5` Rust (18T) | `b3` Python |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benford ($D_1, D_2, D_{12}$, Arc) | 3.99 | 82.86 | **20.75×** | 3.59 | 94.00 | **26.18×** | 4.52 | 325.00 | **71.86×** | 1.55 | 161.01 |
| Structuring ($O(V+E)$) | 1.31 | 5.18 | **3.95×** | 1.60 | 6.00 | **3.75×** | 2.08 | 25.00 | **11.99×** | 1.15 | 8.82 |
| Motifs (Topo Cycles + Layering) | 14.80 | 812.11 | **54.88×** | 13.42 | 1,216.00 | **90.61×** | 19.82 | 3,748.00 | **189.07×** | 12.02 | 1,871.40 |
| PageRank (46 iters) | 16.69 | 67.42 | **4.04×** | 20.01 | 83.00 | **4.15×** | 27.23 | 868.00 | **31.87×** | 16.29 | 99.74 |
| PPR (55 iters) | 14.36 | 52.61 | **3.66×** | 17.82 | 80.00 | **4.49×** | 28.24 | 369.00 | **13.07×** | 13.23 | 74.12 |
| Features ($V \times 16$) | 3.15 | 343.52 | **108.93×** | 3.22 | 90.00 | **27.91×** | 4.38 | 843.00 | **192.59×** | 2.53 | 1,089.22 |
| iForest Fit ($T=200$) | 1.46 | 130.19 | **88.93×** | 1.32 | 190.00 | **144.04×** | 1.88 | 132.00 | **70.15×** | 1.09 | 395.68 |
| iForest Score ($N=100\text{k}$) | 25.02 | 499.14 | **19.95×** | 24.28 | 4,621.00 | **190.30×** | 31.90 | 4,012.00 | **125.76×** | 16.61 | 559.84 |
| **Total Compute (median)** | **80.62** | **1,996.82** | **24.77×** | **85.84** | **6,347.00** | **73.94×** | **119.86** | **10,702.00**† | **89.28×**† | **64.32** | **4,265.70** |

*†On `mm4`, `stata_mm4` reports overall `scale_ms_median = 10,702.00 ms` (`89.28×` vs `119.86 ms`), while the sum of its per-stage `scale_stage_timings` is `10,319.00 ms` (`86.09×`).*

### Table 3: Parity Dataset (`parity.csv`: $V = 2{,}000, E = 10{,}000$, from `benchmarks/results.json`)

Note: `rust_parity` is `null` in `benchmarks/results.json`; the recorded `benchmarks/results.json` timings for `parity.csv` across Python, R, and StataNow are:

| Engine Key | Host | Cold Load (ms) | Total Compute (ms) | Cold Total (ms) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|
| `python_m4` | `m4` | 4.55 | 113.38 | 118.40 | 164.47 |
| `python_b3` | `b3` | 7.82 | 282.89 | 291.26 | 167.27 |
| `r_m5` | `m5` | 8.00 | 492.00 | 500.00\* | — |
| `stata_mm4` | `mm4` | 224.00 | 277.00 | 501.00\* | — |
| `rust_parity` | — | — | `null` | — | — |

*\*`r_m5` and `stata_mm4` Cold Total shown as `parity_load_ms + parity_ms` (note Stata's `parity_stage_timings.total_compute_ms = 271.00 ms` vs `parity_ms = 277.00 ms`).*

### Table 4: Real Empirical Validation (`benchmarks/results.json`, `python_b3` / `python_m4`)

Data sources and row counts are documented in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md). Full Rust subgroup and robustness replications are documented in [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md).

- **CMS Open Payments (PY 2025, $N = 20{,}000$ records, total volume $\$135{,}489{,}828.62$, $1{,}628$ accounts, $1{,}590$ dangling recipients):**
  - `python_b3`: cold load `148.88 ms`, median compute `285.11 ms` (`70,147 edges/s`), cold total `439.00 ms`, peak RSS `178.38 MB`. (`python_m4`: cold load `98.88 ms`, median compute `108.40 ms`).
  - $D_1$: $\chi^2 = 372.84$ ($p = 1.20 \times 10^{-75}$), $\mathrm{MAD} = 0.011542$ (**Acceptable conformity**).
  - $D_2$: $\chi^2 = 1{,}468.95$ ($p = 9.75 \times 10^{-311}$), $\mathrm{MAD} = 0.023464$ (**Nonconformity**).
  - $D_{12}$: $\chi^2 = 4{,}028.17$ ($p = 0.0$ underflow $< 10^{-308}$), $\mathrm{MAD} = 0.003359$ (**Nonconformity**).
  - Mantissa Arc: $L_2 = 0.001278$ ($p = 7.91 \times 10^{-12}$), $\bar{m} = 0.4872$, $s_m^2 = 0.0855$, $\mathrm{OOM} = 6.56$.
  - Graph forensics: `7` fan-out structuring alerts near $\$10{,}000$, `0` fan-in alerts, `0` topological/temporal cycles, `0` layering chains (strictly bipartite payer $\to$ payee ledger).
- **FDIC Call Reports ($N = 20{,}000$ bank-quarters across 500 banks, `total_assets`):**
  - `python_b3`: cold load `17.88 ms`, median compute `364.07 ms`, cold total `392.87 ms`, peak RSS `179.92 MB`. (`python_m4`: cold load `6.62 ms`, median compute `159.57 ms`).
  - $D_1$: $\chi^2 = 163.27$ ($p = 3.32 \times 10^{-31}$), $\mathrm{MAD} = 0.008880$ (**Acceptable conformity**).
  - $D_2$: $\chi^2 = 12.07$ ($p = 0.2092$), $\mathrm{MAD} = 0.002136$ (**Close conformity**).
  - $D_{12}$: $\chi^2 = 302.91$ ($p = 4.07 \times 10^{-25}$), $\mathrm{MAD} = 0.001092$ (**Close conformity**).
  - Mantissa Arc: $L_2 = 0.003320$ ($p = 1.47 \times 10^{-29}$), $\bar{m} = 0.4848$, $s_m^2 = 0.0884$, $\mathrm{OOM} = 6.55$.
  - **Nigrini Excess-Power Finding:** At $N = 20{,}000$, Pearson $\chi^2$ rejects $D_1$ and $D_{12}$ overwhelmingly even though scale-invariant MAD establishes **Acceptable** and **Close** conformity.

### Table 5: Live `b3` Rust vs. Python Subprocess Parity & Memory Run (`benchmarks/parity_summary.json`)

Executed on host `b3` (`AMD Ryzen 7 6800H with Radeon Graphics`, 16 CPUs) via [`benchmarks/compare_parity.py`](benchmarks/compare_parity.py):

| Dataset | Scale / Rows | Rust Compute (ms) | Python Compute (ms) | Compute Speedup | Rust Peak RSS (MB) | Python Peak RSS (MB) | Memory Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| `parity.csv` | $V=2\text{k}, E=10\text{k}$ | **8.40** | 282.89 | **33.69×** | 94.04 | 168.01 | 1.79× less |
| `scale.csv` (3 runs) | $V=100\text{k}, E=1\text{M}$ | **127.22** | 4,265.70 | **33.53×** | 189.48 | 847.07 | **4.47× less** |
| `cms_open_payments_real.csv` | 20,000 payments | **7.69** | 285.11 | **37.06×** | 96.16 | 178.38 | 1.86× less |
| `fdic_call_reports_real.csv` | 20,000 bank-qtrs | **7.33** | 364.07 | **49.70×** | 96.91 | 179.92 | 1.86× less |

---

## Mathematical Formulation & Implemented Estimators

Complete derivations, numerical stability proofs, and edge-case semantics are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 1. Dual CSR/CSC Directed Weighted Transaction Multigraph
A payment ledger is modeled as $G = (V, E, \mathrm{src}, \mathrm{dst}, w, t)$ with $w_e \in (0, \infty)$ and $t_e \in \mathbb{Z}$. `TransactionGraph` stores contiguous edge Structure-of-Arrays vectors alongside both Compressed Sparse Row (outgoing $\delta^+(u)$) and Compressed Sparse Column (incoming $\delta^-(v)$) slices. Each vertex slice is canonically sorted by $(t_e, \text{neighbor}(e), e)$, guaranteeing deterministic traversal and linear-time temporal scans. Compensated vertex strengths $s^+(u) = \sum_{e \in \delta^+(u)} w_e$ and $s^-(v) = \sum_{e \in \delta^-(v)} w_e$ use Neumaier (1974) summation.

### 2. Exact $O(V + E)$ Structuring (Smurfing) Detection
Under 31 U.S.C. §§ 5313, 5324 ($\tau_{\mathrm{CTR}} = \$10{,}000$), a rolling window $[t_a, t_b]$ ($t_b - t_a \le \Delta t$) on band-qualifying edges $S = \{e : \tau_{\min} \le w_e < \tau_{\max}\}$ triggers a fan-in (or fan-out) alert iff $|S| \ge m_{\min}$, distinct counterparties $k \ge k_{\min}$, and $W(S) = \sum_{e \in S} w_e \ge \tau_{\mathrm{agg}}$. With threshold-proximity weight $\pi(e) = (w_e - \tau_{\min})/(\tau_{\max} - \tau_{\min})$, the composite structuring intensity is:

$$\sigma(S) = \left(\frac{W(S)}{\tau_{\mathrm{CTR}}}\right)\left(\frac{1}{2} + \frac{1}{2c}\sum_{e \in S}\pi(e)\right)\left(\frac{k}{c}\right)$$

Implemented via a linear two-pointer sweep, epoch-stamped $O(1)$ counterparty tracking, `i128` overflow-free timestamp deltas, and a zero-subtraction two-stack `SlidingNeumaierQueue`.

### 3. Bounded-Length Elementary Cycles & Causal Layering Chains
- **Topological Simple Cycles (`CycleMode::TopologicalSimple`):** Minimum-root canonicalization $v_0 = \min_j v_j$ (Johnson 1975) with epoch-stamped reverse-BFS distance pruning $d + 1 + b_{v_0}(w) \le L_{\max}$.
- **Temporal Flow Cycles (`CycleMode::TemporalFlow`) & Layering Chains:** Causal monotonicity $t_{e_{j-1}} \le t_{e_j} \le t_{e_0} + \Delta t$ and hop-by-hop retention $\alpha_{\min} \le w_{e_j}/w_{e_{j-1}} \le \alpha_{\max}$, using binary search (`partition_point`) over sorted CSR slices. Explicit `max_results` / `max_chains` caps set `truncated = true` whenever hit.

### 4. Sparse Power-Iteration PageRank & Personalized PageRank (PPR)
Given row-stochastic transition matrix $\mathbf{P}$ (`AmountWeighted`, `UnweightedMultigraph`, or `UnweightedSimple`), dangling indicator $\mathbf{a}$, damping $\alpha \in (0, 1)$, teleportation distribution $\mathbf{v} \in \Delta^{n-1}$, and dangling redistribution $\mathbf{d} \in \{\mathbf{v}, \frac{1}{n}\mathbf{1}\}$:

$$\mathbf{r}^* = \alpha \mathbf{P}^\top \mathbf{r}^* + \alpha\left(\mathbf{a}^\top \mathbf{r}^*\right)\mathbf{d} + (1 - \alpha)\mathbf{v}$$

Because $\tilde{\mathbf{P}} = \mathbf{P} + \mathbf{a}\mathbf{d}^\top$ is row-stochastic, power iteration satisfies the Banach $L_1$ error bound:

$$\|\mathbf{r}^{(t+1)} - \mathbf{r}^*\|_1 \le \frac{\alpha}{1 - \alpha}\|\mathbf{r}^{(t+1)} - \mathbf{r}^{(t)}\|_1$$

At $\alpha = 0.85$ and $\varepsilon = 10^{-12}$, guaranteed true error is $\le 5.67 \times 10^{-12} \ll 10^{-10}$.

### 5. Benford's Law Forensics (Nigrini 2012)
Exact decimal significand extraction produces theoretical distributions for first-digit ($D_1 \in \{1..9\}, \nu = 8$), second-digit ($D_2 \in \{0..9\}, \nu = 9$), and first-two-digits ($D_{12} \in \{10..99\}, \nu = 89$):

$$p_1(d) = \log_{10}\!\left(1 + \frac{1}{d}\right), \qquad p_2(d) = \sum_{k=1}^{9}\log_{10}\!\left(1 + \frac{1}{10k + d}\right), \qquad p_{12}(d) = \log_{10}\!\left(1 + \frac{1}{d}\right)$$

For observed counts $O_d$, proportions $\hat{p}_d = O_d / N$, and expected counts $E_d = N p_d$, `amlgraph` computes Pearson $\chi^2 = \sum_d (O_d - E_d)^2 / E_d$, $G = 2\sum_{O_d>0} O_d \ln(O_d/E_d)$, Nigrini $\mathrm{MAD} = \frac{1}{K}\sum_d |\hat{p}_d - p_d|$ (classified per Nigrini 2012, Table 7.1), continuity-corrected $Z_d$, and the Mantissa Arc Test $L_2 = \bar{C}^2 + \bar{S}^2$ ($p_{\mathrm{arc}} = \exp(-N L_2)$). Exact p-values use Lanczos $\ln\Gamma(z)$, series/Lentz continued-fraction regularized incomplete gamma $Q(\nu/2, \chi^2/2)$, and $\mathrm{erfc}(|Z_d|/\sqrt{2})$.

### 6. Multi-Threaded Isolation Forest & 16-Feature Account Matrix
Following Liu, Ting & Zhou (2008, ICDM), each tree subsamples $\psi = \min(\psi_{\text{cfg}}, N)$ rows via Bentley–Floyd $O(\psi)$ sampling without replacement using an independent `Xoshiro256++` stream and enforces strict IEEE-754 interval splits (`min_v < split <= max_v`). Path lengths adjust unsuccessful leaves via:

$$c(n) = 2H(n - 1) - \frac{2(n - 1)}{n} \quad (n > 2), \qquad s(\mathbf{x}, \psi) = 2^{-\frac{E[h(\mathbf{x})]}{c(\psi)}}$$

Both `HarmonicMode::EulerMascheroni` (default, matching Liu et al. 2008 and scikit-learn) and `HarmonicMode::ExactHarmonic` are implemented. `AccountFeatureBuilder` constructs the $V \times 16$ account feature matrix (degrees, compensated volumes, net flow imbalance, counterparty concentration, Welford moments, structuring counts/intensity, cycle/layering participation, $\log_{10}$ PageRank, and $\log_{10}$ PPR risk) following Weber et al. (2019).

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

The compiled binary is written to `target/release/amlgraph`.

### CLI Commands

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

# Cold + warm end-to-end timing benchmark (or --input synthetic)
./target/release/amlgraph bench \
  --input benchmarks/data/scale.csv \
  --runs 3 \
  --warmup 0 \
  --threads 8
```

Specialized subcommands (`benford`, `structuring`, `motifs`, `pagerank`, `ppr`, `iforest`, `pipeline`, `version`) are documented via `./target/release/amlgraph help`.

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
        "fan_in={} cycles={} pr_iters={} ppr_iters={} d1_mad={:.6} top={:?}",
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

### Python, R & Stata Wrappers (`wrappers/`)

Zero-extra-crate wrappers invoke the compiled `amlgraph` binary via temporary CSV/JSON marshaling:
- **Python:** [`wrappers/python/amlgraph_py.py`](wrappers/python/amlgraph_py.py) (stdlib + NumPy, typed dataclasses)
- **R:** [`wrappers/r/amlgraph.R`](wrappers/r/amlgraph.R) (base R + optional `data.table`/`jsonlite`)
- **Stata:** [`wrappers/stata/amlgraph.ado`](wrappers/stata/amlgraph.ado) (pure Stata 16+ / Mata populating `e()` and `r()`)

---

## Numerical Parity & Verification

Parity targets: $\le 10^{-10}$ on PageRank/PPR, exact integer parity on structuring and motif counts, and $\le 10^{-10}$ on Benford $\chi^2$/MAD.

| Comparison & Source | Dataset | PR `max_abs_diff` (iters) | PPR `max_abs_diff` (iters) | Benford `max_abs_diff` | Structuring `(in, out)` | Motifs `(topo, temp, lay)` | iForest `c(psi)` diff |
|---|---|---:|---:|---:|---|---|---|
| `r_m5` vs `python_b3` (`results.json`) | `parity.csv` | `1.30e-18` (63/63) | `9.71e-17` (74/74) | `2.03e-13` ($D_2\ G$) | Exact `(2, 2)` | Exact `(196, 2, 5)` | `0.0` |
| `stata_mm4` vs `python_b3` (`results.json`) | `parity.csv` | `1.30e-18` (63/63) | `1.39e-17` (74/74) | `2.82e-12` ($D_1\ G$) | Exact `(2, 2)` | Exact `(196, 2, 5)` | `0.0` |
| `r_m5` vs `python_b3` / `rust_m5` (`results.json`) | `scale.csv` (top-20) | `1.00e-18` (46/46) | `7.63e-16` (55/55) | `0.0` vs `rust_m5` ($D_1\ \chi^2$, MAD) | Exact `(3, 4)` | Exact `(2991, skipped, 14)` | `0.0` |
| `stata_mm4` vs `python_b3` / `rust_m5` (`results.json`) | `scale.csv` (top-20) | `4.07e-20` (46/46) | `1.39e-17` (55/55) | `2.01e-13` ($D_1\ \chi^2$), `6.18e-18` (MAD) | Exact `(3, 4)` | Exact `(2991, skipped, 14)` | `0.0` |
| Rust vs Python (`parity_summary.json`) | `parity.csv` | `8.67e-19` (63/63) | `1.39e-17` (74/74) | `2.55e-15` (MAD `0.0`) | Exact `(2, 2)` | Exact `(196, 2, 5)` | `0.0` (Spearman `0.9847`) |
| Rust vs Python (`parity_summary.json`) | `scale.csv` (top-20) | `5.42e-20` (46/46) | `6.94e-18` (55/55) | `4.88e-15` (MAD `0.0`) | Exact `(3, 4)` | Exact `(2991, skipped, 14)` | `0.0` |
| Rust vs Python (`parity_summary.json`) | `cms_open_payments_real.csv` | `2.17e-19` (8/8) | `2.08e-17` (175/175) | `9.44e-16` (MAD `0.0`) | Exact `(0, 7)` | Exact `(0, 0, 0)` | `0.0` (Spearman `0.9521`) |
| Rust vs Python (`parity_summary.json`) | `fdic_call_reports_real.csv` | — | — | `9.02e-16` (MAD `0.0`) | — | — | `0.0` |

*Topological cycle `count_by_length` matches identically across engines: `{2: 7, 3: 33, 4: 156}` on `parity.csv` and `{2: 48, 3: 366, 4: 2577}` on `scale.csv`. Across all four `rust_*` runs in `benchmarks/results.json`, `key_estimates` are identical (`benford_d1_chi2 = 10.049073227332233`, `benford_d1_mad = 0.00026140075687930805`, `cycles_detected = 2991`, `layering_chains_detected = 14`, `pagerank_iterations = 46`, `ppr_iterations = 55`, `iforest_flagged_count = 1198`).*

### Run the Local Verification Suite

```bash
bash scripts/verify.sh
```

`scripts/verify.sh` executes four mandatory gates:
1. `[1/4]` Confirms zero `.github/workflows` files exist.
2. `[2/4]` `cargo fmt --all -- --check`
3. `[3/4]` `cargo clippy --workspace --all-targets -- -D warnings`
4. `[4/4]` `cargo test --workspace --release` (**57 tests**: 38 in `integration_tests`, 14 in `core_rigor`, 5 in `cli_tests`).

Audit findings and numerical edge-case fixes (`l2_norm` subnormal fallback, small-$x$ `chi2_inv_cdf` relative convergence, upper-tail `normal_inv_cdf`, CLI config wiring) are documented in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md).

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most—and where baselines use compiled C/C++:** Rust delivers its largest speedups on 16-feature extraction (`27.91×`–`192.59×`), Isolation Forest fit (`70.15×`–`144.04×`), Isolation Forest scoring vs R/Stata (`125.76×`–`190.30×`), Benford digit extraction (`20.75×`–`71.86×`), and bounded-length motif DFS (`54.88×`–`189.07×`, while enumerating full vertex lists rather than using $L \le 4$ matrix-trace count shortcuts). On sparse PageRank and PPR, Python (`scipy.sparse`) and R (`Matrix`) call compiled C/C++ CSR SpMV loops, narrowing Rust's compute edge to `3.66×`–`4.49×` (while still beating StataNow Mata by `13.07×`–`31.87×` and cutting peak RSS by `4.47×` vs Python on `b3`).
- **CSV ingestion bottleneck vs multi-core compute:** On `scale.csv` ($E = 10^6$), cold CSV load (`123.74 ms`–`150.77 ms`) already exceeds total multi-threaded compute (`64.32 ms`–`119.86 ms`), accounting for **68.8%** of cold total wall time on `rust_ms5`. Multi-query workflows should construct `TransactionGraph` and `PreparedPageRankGraph` once in memory.
- **Scale benchmark omissions & `results.json` nulls:** `temporal_cycles` was skipped on `scale.csv` (`null` in `r_m5` and `stata_mm4`) due to temporal path fan-out at $E = 10^6$. In `benchmarks/results.json`, `rust_b3`, `rust_parity`, and `host_info` are `null`; `b3` Rust measurements come from `benchmarks/parity_summary.json`.
- **Cross-PRNG Isolation Forest equivalence:** Rust (`Xoshiro256++`), scikit-learn (Mersenne Twister), R, and Stata use distinct PRNGs, so cross-engine Isolation Forest parity validates identical $c(\psi)$ (`0.0` diff), shape, mean-score proximity, and rank correlation (Spearman $\rho = 0.9847$ on `parity.csv`, $0.9521$ on CMS Open Payments) rather than identical split trees.
- **Combinatorial bounds on dense hubs:** Elementary cycle and layering search can expand exponentially on high-degree super-hubs; always set `max_results` / `max_chains` and inspect `truncated` before treating counts as exhaustive.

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

## License

MIT License — see [`LICENSE`](LICENSE).
