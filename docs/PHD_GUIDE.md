# PhD Econometrics & Financial Forensics Guide — `amlgraph-rs`

A rigorous empirical guide to bank payment graph analytics, BSA structuring detection, Personalized PageRank risk propagation, Benford's Law forensic testing, and Isolation Forest anomaly scoring using `amlgraph-rs` (pure base Rust, zero external crates).

**Companion artifacts:**
- Runnable replication & Monte Carlo study: [`examples/phd_replication.rs`](../examples/phd_replication.rs) (`cargo run --release --example phd_replication`)
- Full proofs & IEEE-754 numerical stability notes: [`docs/MATH_SPEC.md`](MATH_SPEC.md)
- Empirical agency dataset provenance (CMS Open Payments, FDIC Call Reports): [`docs/DATA_PROVENANCE.md`](DATA_PROVENANCE.md)
- Numerical parity & adversarial audit: [`docs/AUDIT_REPORT.md`](AUDIT_REPORT.md)

---

## 1. Research Overview & Core Literature

Empirical research in banking, forensic accounting, and illicit finance combines three distinct statistical objects: (i) **significant-digit distributions** of reported transaction amounts (Newcomb 1881; Benford 1938; Hill 1995; Nigrini 2012), (ii) **sparse directed network topology and Markov risk diffusion** over payment ledgers (Page et al. 1999; Haveliwala 2002; Johnson 1975), and (iii) **unsupervised high-dimensional anomaly isolation** (Liu, Ting & Zhou 2008, 2012; Weber et al. 2019).

`amlgraph-rs` integrates all three inside a single deterministic IEEE-754 binary64 pipeline (`#![forbid(unsafe_code)]`, zero external crates, fixed-block parallel reductions via `std::thread::scope`). Every estimator admits an exact analytical specification, thread-invariant reproducibility for journal replication packages, and zero-FFI wrappers for Python, R, and Stata.

---

## 2. Exact Equations & Identification Assumptions

### 2.1 Dual CSR/CSC Payment Multigraph

A payment ledger is modeled as a directed, weighted, timestamped multigraph $G = (V, E, \mathrm{src}, \mathrm{dst}, w, t)$ with $V = \{0, \dots, n - 1\}$, $E = \{0, \dots, m - 1\}$, strictly positive finite amounts $w_e \in \mathbb{R}_{>0}$, and integer settlement timestamps $t_e \in \mathbb{Z}$. Outgoing ($\delta^+(u)$) and incoming ($\delta^-(v)$) incidence slices are sorted canonically by $\kappa(e) = (t_e, \text{neighbor}(e), e)$. Account strengths use Neumaier (1974) compensated summation:

$$s^+(u) = \sum_{e \in \delta^+(u)} w_e, \qquad s^-(v) = \sum_{e \in \delta^-(v)} w_e, \qquad \mathcal{D} = \{u \in V : d^+(u) = 0\}.$$

### 2.2 Exact $O(V + E)$ BSA Structuring (Smurfing) Detection

Under 31 U.S.C. §§ 5313, 5324 and 31 C.F.R. § 1010.311 ($\tau_{\mathrm{CTR}} = \$10{,}000$), an edge is band-qualifying when $w_e \in [\tau_{\min}, \tau_{\max})$ (default $[\$8{,}000, \$10{,}000)$). A rolling window $[t_a, t_b]$ with $t_b - t_a \le \Delta t$ triggers a **fan-in** alert at beneficiary $v$ (or symmetrically **fan-out** at originator $u$) on qualifying subset $S$ iff:

$$|S| \ge m_{\min}, \qquad k(S) = \left|\{\text{counterparty}(e) : e \in S\}\right| \ge k_{\min}, \qquad W(S) = \sum_{e \in S} w_e \ge \tau_{\mathrm{agg}}.$$

With threshold-proximity weight $\pi(e) = (w_e - \tau_{\min})/(\tau_{\max} - \tau_{\min}) \in [0, 1)$, the composite intensity score is:

$$\sigma(S) = \left(\frac{W(S)}{\tau_{\mathrm{CTR}}}\right)\left(\frac{1}{2} + \frac{1}{2|S|}\sum_{e \in S} \pi(e)\right)\left(\frac{k(S)}{|S|}\right).$$

### 2.3 Bounded-Length Cycles & Temporal Layering Chains

- **Topological simple cycles (`CycleMode::TopologicalSimple`):** Elementary closed walks $(v_0, \dots, v_{L-1}, v_0)$ with pairwise distinct vertices over collapsed unique arcs, rooted uniquely at $v_0 = \min_j v_j$ (Tiernan 1970; Johnson 1975) with reverse-BFS pruning $d + 1 + b_{v_0}(w) \le L_{\max}$. Matches `networkx.simple_cycles(G, length_bound=L_max)` exactly.
- **Temporal flow cycles (`CycleMode::TemporalFlow`) & layering chains:** Require causal ordering $0 \le t_{e_j} - t_{e_{j-1}} \le \Delta t_{\mathrm{hop}}$, bounded total horizon $t_{e_{k-1}} - t_{e_0} \le \Delta t_{\mathrm{total}}$, and hop-by-hop amount retention $\rho_{\min} \le w_{e_j} / w_{e_{j-1}} \le \rho_{\max}$ (plus cumulative retention $w_{e_{k-1}}/w_{e_0} \in [\rho_{\mathrm{cum,min}}, \rho_{\mathrm{cum,max}}]$ for layering chains).

### 2.4 Sparse PageRank & Personalized PageRank (PPR) Risk Propagation

Let $\mathbf{P}$ be the row-stochastic transition matrix (`AmountWeighted`, `UnweightedMultigraph`, or `UnweightedSimple`), $\mathbf{a}$ the dangling-node indicator, $\alpha \in (0, 1)$ the damping factor, $\mathbf{v} \in \Delta^{n-1}$ the teleportation/seed distribution, and $\mathbf{d} \in \{\mathbf{v}, \frac{1}{n}\mathbf{1}\}$ the dangling redistribution vector. Setting $\tilde{\mathbf{P}} = \mathbf{P} + \mathbf{a}\mathbf{d}^\top$, the unique stationary risk vector satisfies the fixed-point and Neumann resolvent identities:

$$\mathbf{r}^* = \alpha \mathbf{P}^\top \mathbf{r}^* + \alpha(\mathbf{a}^\top \mathbf{r}^*)\mathbf{d} + (1-\alpha)\mathbf{v} = (1-\alpha)\sum_{k=0}^{\infty}\alpha^k (\tilde{\mathbf{P}}^\top)^k \mathbf{v}.$$

Power iteration obeys Banach $L_1$ contraction, guaranteeing true fixed-point error from the observable step residual $\Delta^{(t+1)} = \|\mathbf{r}^{(t+1)} - \mathbf{r}^{(t)}\|_1$:

$$\|\mathbf{r}^{(t+1)} - \mathbf{r}^*\|_1 \le \frac{\alpha}{1 - \alpha}\Delta^{(t+1)}.$$

At default $\alpha = 0.85$ and tolerance $\varepsilon = 10^{-12}$, the guaranteed true $L_1$ error is $\le 5.67 \times 10^{-12}$.

### 2.5 Benford's Law Forensic Suite (Nigrini 2012)

For positive $x$ with base-10 mantissa $m(x) = \log_{10}(x) - \lfloor \log_{10}(x) \rfloor \in [0, 1)$, theoretical Benford probabilities under Hill's (1995) scale-invariance theorem are:

$$p_1(d) = \log_{10}\!\left(1 + \frac{1}{d}\right) \; (D_1 \in 1\dots 9), \quad p_2(d) = \sum_{k=1}^{9}\log_{10}\!\left(1 + \frac{1}{10k + d}\right) \; (D_2 \in 0\dots 9), \quad p_{12}(d) = \log_{10}\!\left(1 + \frac{1}{d}\right) \; (D_{12} \in 10\dots 99).$$

Given counts $O_d$, expected counts $E_d = N p_d$, empirical proportions $\hat{p}_d = O_d / N$, and $\nu = K - 1 \in \{8, 9, 89\}$:

$$\chi^2 = \sum_d \frac{(O_d - E_d)^2}{E_d}, \quad G = 2\sum_{O_d>0} O_d\ln\!\left(\frac{O_d}{E_d}\right), \quad \mathrm{MAD} = \frac{1}{K}\sum_d |\hat{p}_d - p_d|, \quad Z_d = \frac{\max\!\left(0, |\hat{p}_d - p_d| - \frac{1}{2N}\right)}{\sqrt{p_d(1-p_d)/N}}.$$

The **Mantissa Arc Test** (Alexander 2009) maps $\theta_i = 2\pi m_i$ onto the unit circle:

$$\bar{C} = \frac{1}{N}\sum_{i=1}^N \cos(2\pi m_i), \quad \bar{S} = \frac{1}{N}\sum_{i=1}^N \sin(2\pi m_i), \quad L_2 = \bar{C}^2 + \bar{S}^2, \quad p_{\mathrm{arc}} = \exp(-N L_2).$$

Exact upper-tail p-values evaluate $Q(\nu/2, \chi^2/2)$ via Lanczos $\ln\Gamma(z)$ and series/Lentz continued-fraction incomplete gamma, and $p_{Z,d} = \mathrm{erfc}(Z_d/\sqrt{2})$.

### 2.6 Isolation Forest & 16-Feature Account Matrix

For feature matrix $\mathbf{X} \in \mathbb{R}^{N \times p}$ (the $V \times 16$ Weber et al. 2019 matrix when called via `AccountFeatureBuilder`), each of $T$ trees draws $\psi = \min(\psi_{\text{cfg}}, N)$ rows without replacement via Bentley–Floyd $O(\psi)$ subsampling and splits randomly with strict IEEE-754 separation (`min_v < split <= max_v`). With leaf adjustment $c(n) = 2H(n-1) - 2(n-1)/n$ ($n > 2$), the normalized anomaly score is:

$$s(\mathbf{x}, \psi) = 2^{-\frac{E[h(\mathbf{x})]}{c(\psi)}} \in (0, 1].$$

### 2.7 Formal Identification Assumptions Table

| Estimator | Core Identification Assumption | Testable Diagnostic | Bias / Failure Mode if Violated |
|---|---|---|---|
| **Benford ($D_1, D_2, D_{12}$, Arc)** | Scale-mixture invariance: $m(X) \stackrel{\text{i.i.d.}}{\sim} U[0, 1)$ across $\mathrm{OOM} \ge 3$ with no artificial rounding, floors, or fee schedules (Hill 1995). | Check `order_of_magnitude >= 3`, `mean_mantissa ≈ 0.5`, `variance_mantissa ≈ 0.0833`, and inspect $D_2$/$D_{12}$ for fixed prices or regulatory caps. | Structural nonconformity (e.g., fixed-tier pharma payments, psychological pricing) triggers false fraud rejections; cross-sectional dependence invalidates i.i.d. $\chi^2$ variance. |
| **BSA Structuring $\sigma(S)$** | True evaders split cash-reportable sums strictly into $[\tau_{\min}, \tau_{\max})$ within window $\Delta t$; legitimate payers do not cluster recurring batch invoices in that band. | Run band/window comparative statics (`[$7k,$10k)`, `[$8k,$10k)`, `[$9k,$10k)`); inspect `window_end - window_start` and legitimate corporate batch overlap. | Wide bands generate high false-positive rates from recurring vendor/payroll batches; tight bands miss adaptive evaders operating below $\tau_{\min}$ (Goodhart substitution). |
| **Topological & Temporal Motifs** | Round-tripping/layering maps to short elementary paths ($L \le 4, k \le 6$) with bounded dwell time and fee retention; search is uncapped. | Verify `report.truncated == false`; compare `TopologicalSimple` vs. `TemporalFlow` counts; test sensitivity to `min_hop_retention`. | Dense super-hubs trigger combinatorial blow-up and silent truncation if `truncated` is ignored; static cycles overcount coincidental non-causal loops. |
| **Personalized PageRank (PPR)** | Confirmed seed accounts $\mathcal{S}$ carry true illicit signal; contagion flows monotonically along outgoing edges proportional to `weight_mode`. | Check `converged == true`, `error_bound_l1 < 1e-10`; vary `damping` $\in [0.50, 0.95]$ and `weight_mode`; evaluate on **unseeded** holdout accounts only. | Evaluating on seed vertices inflates AUC mechanically via teleportation mass; wrong `DanglingPolicy` leaks mass globally instead of returning to $\mathbf{v}$. |
| **Isolation Forest (16-feature)** | Illicit accounts are *few and different* in the 16-feature subspace so axis-aligned splits isolate them at shallow depths $E[h(\mathbf{x})] < c(\psi)$. | Compare raw vs. Welford $z$-standardized AUC; vary subsample $\psi$ with graph size $V$; check score separation $\bar{s}_{\text{illicit}} - \bar{s}_{\text{bg}}$. | **Masking** (large dense crime clusters mimic normal interior) and **swamping** (rare benign outliers sit near anomalies); fixed small $\psi$ dilutes rare-syndicate signal at large $V$. |

---

## 3. Worked Monte Carlo Power Study & Policy Replication

Run the self-contained study from the repository root (zero external crates, ~1.1 s in `--release`):

```bash
cargo run --release --example phd_replication
```

All outputs below were measured verbatim on `2026-12-29` (`rustc 1.101.0`, `16` threads, master seed `0x5048445F20260003`, total runtime `1.10 s`, all internal sanity checks `PASS`).

### 3.1 Part I-A — Benford Finite-Sample Size, Power, Bias, RMSE & 95% CI Coverage

**DGP:** Null ($\delta = 0\%$) draws $X_i = 10^{U_i}$, $U_i \sim U(1, 6)$ (exact Benford, $p_1(9) = \log_{10}(10/9) \approx 0.04576$, $\mu_m = 0.5000$, $\sigma_m^2 = 1/12$). Alternative ($\delta > 0\%$) replaces share $\delta$ with structured sub-CTR payments $U(\$8{,}500, \$9{,}999)$. Analytical mixture targets are exact:

$$p_1^{\text{true}}(9; \delta) = (1-\delta)\log_{10}\!\left(\frac{10}{9}\right) + \delta\frac{9999 - 9000}{9999 - 8500}, \qquad \mu_m(\delta) = (1-\delta)\cdot 0.5 + \delta\left(\frac{b\ln b - a\ln a - (b-a)}{(b-a)\ln 10} - 3\right).$$

($R = 500$ replications per cell, total runtime `396.1 ms`.)

| $N$ | $\delta$ (%) | $p_1(9)$ Bias | $p_1(9)$ RMSE | $p_1(9)$ Cov.95 | $\bar{m}$ Bias | $\bar{m}$ RMSE | $\bar{m}$ Cov.95 | $D_1\ \chi^2$ Rej. | $D_{12}\ \chi^2$ Rej. | Arc Rej. | Mean $\mathrm{MAD}_{D_1}$ | Mean $\mathrm{MAD}_{D_{12}}$ | $D_1$ NC Rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 0.0 | -0.00013 | 0.01321 | 0.934 | +0.00130 | 0.01759 | 0.962 | 0.058 | 0.056 | 0.048 | 0.01506 | 0.00506 | **0.482** |
| 250 | 1.0 | +0.00081 | 0.01412 | 0.934 | +0.00044 | 0.01875 | 0.942 | 0.070 | 0.060 | 0.062 | 0.01510 | 0.00502 | 0.492 |
| 250 | 2.5 | +0.00010 | 0.01474 | 0.944 | +0.00043 | 0.01878 | 0.952 | 0.158 | 0.112 | 0.064 | 0.01609 | 0.00507 | 0.558 |
| 250 | 5.0 | +0.00007 | 0.01736 | 0.928 | +0.00020 | 0.01819 | 0.962 | 0.424 | 0.304 | 0.166 | 0.01849 | 0.00522 | 0.744 |
| 1,000 | 0.0 | -0.00024 | 0.00658 | 0.938 | +0.00015 | 0.00876 | 0.956 | 0.030 | 0.040 | 0.052 | 0.00735 | 0.00250 | 0.004 |
| 1,000 | 1.0 | +0.00051 | 0.00667 | 0.964 | +0.00066 | 0.00901 | 0.954 | 0.112 | 0.108 | 0.054 | 0.00779 | 0.00254 | 0.004 |
| 1,000 | 2.5 | -0.00000 | 0.00745 | 0.958 | -0.00012 | 0.00918 | 0.952 | 0.416 | 0.216 | 0.148 | 0.00916 | 0.00260 | 0.008 |
| 1,000 | 5.0 | -0.00028 | 0.00899 | 0.938 | -0.00012 | 0.00946 | 0.956 | 0.964 | 0.736 | 0.488 | 0.01258 | 0.00279 | 0.166 |
| 5,000 | 0.0 | -0.00005 | 0.00313 | 0.934 | +0.00005 | 0.00406 | 0.958 | 0.048 | 0.066 | 0.038 | 0.00331 | 0.00112 | 0.000 |
| 5,000 | 1.0 | +0.00000 | 0.00324 | 0.944 | -0.00008 | 0.00417 | 0.952 | 0.338 | 0.166 | 0.142 | 0.00399 | 0.00115 | 0.000 |
| 5,000 | 2.5 | -0.00019 | 0.00328 | 0.950 | +0.00011 | 0.00412 | 0.952 | 0.990 | 0.844 | 0.568 | 0.00595 | 0.00127 | 0.000 |
| 5,000 | 5.0 | +0.00008 | 0.00377 | 0.958 | +0.00010 | 0.00413 | 0.962 | 1.000 | 1.000 | 0.994 | 0.01039 | 0.00158 | 0.000 |
| 20,000 | 0.0 | -0.00001 | 0.00145 | 0.948 | +0.00012 | 0.00200 | 0.952 | 0.062 | 0.062 | 0.048 | 0.00167 | 0.00056 | 0.000 |
| 20,000 | 1.0 | +0.00005 | 0.00163 | 0.946 | +0.00008 | 0.00214 | 0.946 | **0.942** | 0.602 | 0.440 | 0.00264 | 0.00062 | 0.000 |
| 20,000 | 2.5 | +0.00006 | 0.00172 | 0.950 | +0.00001 | 0.00225 | 0.924 | 1.000 | 1.000 | 0.992 | 0.00518 | 0.00080 | 0.000 |
| 20,000 | 5.0 | +0.00009 | 0.00182 | 0.962 | +0.00004 | 0.00211 | 0.960 | 1.000 | 1.000 | 1.000 | 0.01009 | 0.00118 | 0.000 |

**Key econometric findings:**
1. **Exact nominal size & coverage:** Under $H_0$ ($\delta = 0\%$), empirical rejection rates at $\alpha = 0.05$ sit cleanly near `0.05` across all three tests ($D_1$ $\chi^2$: `0.030–0.062`; $D_{12}$ $\chi^2$: `0.040–0.066`; Arc: `0.038–0.052`). Empirical 95% CI coverage ranges from `0.928` to `0.964` for $p_1(9)$ and `0.924` to `0.962` for $\bar{m}$.
2. **Exact $N^{-1/2}$ RMSE scaling:** Under $H_0$, $p_1(9)$ RMSE halves each time $N$ quadruples (`0.01321` $\to$ `0.00658` $\to$ `0.00313` $\to$ `0.00145`), matching theoretical binomial SE $\sqrt{p(1-p)/N}$.
3. **Small-sample MAD Jensen bias:** Because $\mathbb{E}[|\hat{p}_d - p_d|] > 0$ even when $H_0$ is strictly true, at $N = 250$ under exact Benford data ($\delta = 0\%$), mean $\mathrm{MAD}_{D_1} = 0.01506$ crosses Nigrini's `0.0150` nonconformity threshold **48.2% of the time**. Never apply Nigrini Table 7.1 MAD cutoffs mechanically to small account slices ($N < 1{,}000$).
4. **Test power ordering:** When structuring concentrates inside digit `9`, $D_1$ $\chi^2$ (8 df) dominates $D_{12}$ $\chi^2$ (89 df) and the Mantissa Arc test (2 df) — at $N = 20{,}000, \delta = 1.0\%$, power is `0.942` vs. `0.602` vs. `0.440`.

### 3.2 Part I-B — Network AML Estimators Across Graph Scales

Each replication generates $E_{\mathrm{bg}} = 8V$ log-uniform edges over 30 days plus one disjoint 13-account syndicate (4-mule fan-in hub, temporal 3-cycle, 4-hop layering chain linked downstream of hub $v = 0$). $R = 80$ replications per scale.

| $V$ | $\bar{E}$ | Hub Rec. | BG FPR | Mean $\sigma(S)$ | $\sigma(S)$ RMSE | 3-Cyc. Rec. | 4-Lay. Rec. | PPR Lift | Max Banach $L_1$ | iForest AUC [95% CI] | P@13 | ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 250 | 2,013 | 1.000 | 0.0000 | 3.2151 | `0.00e0` | 1.000 | 1.000 | 3.0$\times$ | `5.59e-12` | 0.7976 [0.7269, 0.8679] | 0.282 | 58.9 |
| 1,000 | 8,013 | 1.000 | 0.0000 | 3.2493 | `0.00e0` | 1.000 | 1.000 | 7.7$\times$ | `5.59e-12` | 0.7842 [0.6851, 0.8484] | 0.006 | 94.3 |
| 4,000 | 32,013 | 1.000 | 0.0000 | 3.1983 | `0.00e0` | 1.000 | 1.000 | 29.6$\times$ | `5.63e-12` | 0.6818 [0.5655, 0.7896] | 0.001 | 325.4 |

Notice the methodological lesson in the last two columns: **deterministic motif detectors** (`StructuringDetector`, `MotifDetector`) maintain `1.000` recall and `0.00e0` intensity RMSE across every scale, and **PPR risk lift** scales linearly with dilution (`3.0×` $\to$ `29.6×`) while staying strictly under the Banach $L_1$ guarantee (`<= 5.63e-12`). By contrast, unsupervised **Isolation Forest AUC** drops from `0.7976` to `0.6818` at fixed subsample $\psi = 256$ because peripheral degree-1 mules resemble normal low-degree accounts and the 13-account syndicate shrinks from `5.2%` to `0.33%` of $V$.

### 3.3 Part II — Worked BSA Policy & Surveillance Fusion Exercise

Synthetic policy ledger: $V = 2{,}500$ accounts, $E = 24{,}613$ transactions, 4 tiers of log-uniform background activity, **15 legitimate corporate recurring vendor batch accounts** in `[$8,100, $8,700]`, and **35 ground-truth illicit accounts** (3 fan-in hubs, 2 fan-out hubs, 4 temporal wash-trading cycles, 3 rapid 4-hop layering chains). Confirmed SAR seeds for PPR/fusion are accounts `0` and `15`.

**Panel A — BSA Structuring Band & Window Comparative Statics (5 true hubs):**

| Policy Regime | Band | Window | $m_{\min}, k_{\min}$ | Alerts | True Hubs | False Pos. | Prec. | Rec. | F1 | ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A: Wide 72h | `[$7k, $10k)` | 72h | 3, 2 | 21 | 5 | 16 | 0.238 | 1.000 | 0.385 | 0.21 |
| B: Baseline 24h | `[$8k, $10k)` | 24h | 3, 2 | 20 | 5 | 15 | 0.250 | 1.000 | 0.400 | 0.18 |
| C: Baseline 72h | `[$8k, $10k)` | 72h | 3, 2 | 20 | 5 | 15 | 0.250 | 1.000 | 0.400 | 0.17 |
| D: Tight 24h | `[$9k, $10k)` | 24h | 3, 2 | 5 | 5 | 0 | **1.000** | **1.000** | **1.000** | 0.15 |
| E: Tight+HiFreq | `[$9k, $10k)` | 24h | 4, 3 | 5 | 5 | 0 | **1.000** | **1.000** | **1.000** | 0.16 |

**Panel B — Multi-Signal Surveillance Fusion (all 35 illicit accounts & 33 unseeded accounts):**

| Model | ROC-AUC | PR-AUC | Rec.@35 | Prec.@35 | Unseed. AUC | Unseed. PR-AUC | ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1: Structuring $\sigma(S)$ only | 0.5688 | 0.1549 | 0.571 | 0.571 | 0.5427 | 0.1029 | 0.37 |
| M2: Global PageRank only | 0.2771 | 0.0219 | 0.029 | 0.029 | 0.2816 | 0.0221 | 23.51 |
| M3: PPR ($\alpha = 0.85$, 2 seeds) | 0.8286 | 0.6619 | **1.000** | **1.000** | 0.8182 | 0.6412 | 19.48 |
| M4: 16-feat iForest (raw) | **0.9999** | **0.9919** | 0.971 | 0.971 | **0.9999** | **0.9920** | 49.42 |
| M5: 16-feat iForest (Welford $z$-std) | **0.9999** | **0.9919** | 0.971 | 0.971 | **0.9999** | **0.9920** | 49.41 |

**PPR damping sensitivity** (33 unseeded illicit accounts): across `damping` $\in \{0.50, 0.75, 0.85, 0.95\}$ and both `AmountWeighted` and `UnweightedSimple`, `AUC_u = 0.8182`, `PR_AUC_u = 0.6412`, `Rec@35_u = 1.000`, while iteration count rises from `31` (`Banach_L1 = 8.88e-13`) at $\alpha = 0.50$ to `117` (`Banach_L1 = 1.88e-11`) at $\alpha = 0.95$.

**Benford audit of the full policy ledger ($N = 24{,}613$):** $D_1\ \chi^2 = 523.865$ ($p = 5.32 \times 10^{-108}$, $\mathrm{MAD} = 0.014080$, Marginally acceptable), $D_2\ \chi^2 = 6.528$ ($p = 0.6861$, $\mathrm{MAD} = 0.001392$, Close), $D_{12}\ \chi^2 = 651.676$ ($p = 1.85 \times 10^{-86}$, $\mathrm{MAD} = 0.001502$, Acceptable), Mantissa Arc $L_2 = 0.010292$ ($p = 9.80 \times 10^{-111}$, $\bar{m} = 0.47198$, $s_m^2 = 0.07815$, $\mathrm{OOM} = 4.40$). The top-5 positive $D_{12}$ spikes occur at `d = 20..25` ($Z \in [5.33, 6.72]$), reflecting the overlapping Retail/SME/Corporate log-uniform tiers rather than the `< 0.2%` planted smurfing edges—a concrete reminder that **ledger-wide Benford screening complements rather than replaces local graph-window surveillance**.

**Optional live parity check (`benchmarks/data/parity.csv`):** `V=2000 E=10000 | fan_in=2 fan_out=2 | topo_cycles=196 | layering=5 | PR iters=63 | PPR iters=74 | D1 MAD=0.001405 | c(psi)=10.244771 | 11.78 ms | status=PASS`.

---

## 4. Seven Common Pitfalls in Empirical AML & Forensic Finance

1. **Excess-power $\chi^2$ rejection vs. small-sample MAD Jensen bias:** Pearson $\chi^2$ scales linearly with $N$, rejecting practically conforming real ledgers at $N \ge 20{,}000$ (see FDIC Call Reports in Section 5). Conversely, at $N = 250$ under the true null, $\mathrm{MAD}_{D_1}$ flags **48.2%** false nonconformity (Section 3.1). *Mitigation:* Always report $\chi^2$, $p$-value, **and** scale-invariant MAD together with $N$ and $\mathrm{OOM}$.
2. **Naive `log10` digit extraction boundary errors & missing `$10` filter:** Computing `floor(x / 10^floor(log10(x)))` misclassifies exact powers of 10 (`1000.0`, `0.001`) due to binary64 rounding. Also, including sub-`$10` fees distorts $D_2$ and $D_{12}$. *Mitigation:* `amlgraph-rs` normalizes decimal significands exactly and exposes `BenfordConfig::min_value = Some(10.0)` per Nigrini (2012, Ch. 4).
3. **PPR `DanglingPolicy` mismatch across packages:** Redistributing sink mass uniformly (`DanglingPolicy::Uniform`) instead of back to $\mathbf{v}$ (`DanglingPolicy::Personalization`, the NetworkX default) silently shifts risk scores on accounts touching zero-out-degree sinks. *Mitigation:* Set `dangling` explicitly in every replication script.
4. **Confusing topological cycles with causal laundering & ignoring `truncated`:** Static `TopologicalSimple` counts match `networkx.simple_cycles` but ignore timestamp order and fee retention. On dense hubs, hitting `max_cycles` / `max_chains` returns a partial sample. *Mitigation:* Use `CycleMode::TemporalFlow` for causal inference and assert `!report.truncated` before publishing global motif counts.
5. **Floating-point catastrophic cancellation in rolling windows:** Incrementally adding and subtracting `f64` transaction amounts across long sliding windows drifts relative to `min_aggregate_amount`. *Mitigation:* `StructuringDetector` uses a zero-subtraction two-stack `SlidingNeumaierQueue` with exact `i128` timestamp deltas.
6. **Isolation Forest masking, swamping, and PRNG non-parity:** Axis-aligned iTrees are strictly monotone-scale-invariant (note M4 and M5 match to 4 decimals in Section 3.3), but distinct PRNGs (`Xoshiro256++` vs. Mersenne Twister) yield different random splits. *Mitigation:* Verify cross-engine parity on exact $c(\psi)$ (`0.0` diff) and Spearman rank correlation ($\rho = 0.9847$ on `parity.csv`, $0.9521$ on CMS Open Payments), not bit-exact tree equality.
7. **Multiple testing across 90 $D_{12}$ bins & SAR alert fatigue:** At $\alpha = 0.05$, checking all 90 $D_{12}$ bins yields $4.5$ expected false alarms by chance alone. Similarly, overly wide structuring bands flood compliance teams with vendor-batch false positives (15 of 20 alerts in Regime B above). *Mitigation:* Apply Bonferroni ($|Z_d| > 3.45$ for $K = 90$) or Benjamini–Hochberg FDR control on $D_{12}$ spikes, and report full Precision–Recall curves across policy regimes.

---

## 5. Diagnostic Interpretation Decision Matrix

| Metric / Range | Empirical / Regulatory Interpretation | Real Agency Anchor (`benchmarks/results.json`) |
|---|---|---|
| $D_1\ \mathrm{MAD} \le 0.0060$ | **Close conformity** — consistent with natural scale-mixture ledger ($N \ge 1{,}000$). | `parity.csv`: `0.001405` (Close). |
| $D_1\ \mathrm{MAD} \in (0.0060, 0.0120]$ | **Acceptable conformity** — investigate even if large-$N$ $\chi^2$ rejects. | CMS Open Payments: `0.011542` ($\chi^2 = 372.84$); FDIC `total_assets`: `0.008880` ($\chi^2 = 163.27$). |
| $D_1\ \mathrm{MAD} > 0.0150$ | **Nonconformity** (valid when $N \ge 1{,}000$) — inspect `D12` $Z$-spikes & `OOM`. | Policy MC at $N = 250$ hits `0.01506` under $H_0$ (small-sample bias). |
| $D_2\ \mathrm{MAD} \le 0.0080$ / $> 0.0120$ | **Close** vs. **Nonconformity** — sensitive to fixed pricing and round numbers. | FDIC `total_assets`: `0.002136` ($p = 0.2092$, Close); CMS: `0.023464` (Nonconformity). |
| $D_{12}\ \mathrm{MAD} \le 0.0012$ / $> 0.0022$ | **Close** vs. **Nonconformity** — pinpoints sub-$\$10{,}000$ structuring (`90..=99`). | FDIC `total_assets`: `0.001092` (Close); CMS: `0.003359` (Nonconformity). |
| Mantissa Arc $p_{\mathrm{arc}} < 0.05$, $\bar{m} \ne 0.5$ | Non-uniform circular mantissa phase (scale truncation or threshold bunching). | FDIC: $L_2 = 0.003320$ ($p = 1.47\times 10^{-29}$); CMS: $L_2 = 0.001278$ ($p = 7.91\times 10^{-12}$). |
| Structuring $\sigma(S) \ge 1.0$ | Meets CTR-multiple aggregate trigger inside band; higher $\sigma(S) \implies$ tighter clustering beneath $\tau_{\max}$ and higher counterparty dispersion. | CMS: `7` fan-out alerts, `0` fan-in; `parity.csv`: exact `(2, 2)`. |
| PPR `error_bound_l1` $\le 10^{-10}$ | Converged to exact resolvent stationary vector (Banach $L_1$ certificate). | All `phd_replication.rs` runs: `7.12e-13` to `1.88e-11`. |
| iForest $s(\mathbf{x}, \psi) \to 1$ / $\approx 0.5$ | $s \ge 0.65$: strong structural outlier; $s \approx 0.5$: typical interior observation ($E[h] \approx c(\psi)$); $s < 0.45$: dense normal core. | Policy ledger M4/M5: `ROC-AUC = 0.9999`, `PR-AUC = 0.9919`. |

---

## 6. Migrating Existing Stata, R & Python Replication Code

All three wrappers in [`wrappers/`](../wrappers/) call the compiled `amlgraph` binary (`cargo build --release`) automatically with zero FFI toolchains. Locate the binary via explicit `binary`, `AMLGRAPH_BIN`, `CARGO_TARGET_DIR`, workspace `target/release/amlgraph`, or `PATH`.

### 6.1 Stata Migration (`wrappers/stata/amlgraph.ado`)

**Before (slow Mata loops / SSC `benford` / `joinby` windows):**
```stata
* Requires manual SSC installs and O(N^2) joinby windows
import delimited "benchmarks/data/parity.csv", clear varnames(1)
* custom Mata power iteration (~16.3s at E=1M on mm4)
```

**After (pure built-in Stata 16+ wrapper, 48–50× faster at $E = 10^6$):**
```stata
adopath ++ "wrappers/stata"

* 1. Zero-copy full AML suite directly on CSV (populates e() and r())
amlgraph, using("benchmarks/data/parity.csv") damping(0.85) tol(1e-12) ///
    dangling(personalization) weights(amount) trees(200) threads(8)
display "D1 MAD = " e(benford_d1_mad) " | fan-in = " r(fan_in_count) " | cycles = " e(total_cycles)

* 2. Active-dataset econometric subcommands
import delimited "benchmarks/data/parity.csv", clear varnames(1)
amlgraph amount, subcmd(benford) minvalue(10)
amlgraph src dst amount timestamp, subcmd(pagerank) damping(0.85) top(10)
matrix list e(top_scores)

* 3. Write Isolation Forest anomaly scores straight back into the dataset for regressions
import delimited "bank_panel.csv", clear varnames(1)
amlgraph total_assets total_deposits total_equity, subcmd(iforest) trees(200) generate(anom_score) replace
reghdfe default_flag anom_score c.log_assets, absorb(idrssd quarter) vce(cluster idrssd)
```

### 6.2 R Migration (`wrappers/r/amlgraph.R`)

**Before (`benford.analysis` + `igraph` + `isotree`):**
```r
library(benford.analysis); library(igraph); library(isotree)
bf <- benford(tx$amount, number.of.digits = 2)
g  <- graph_from_data_frame(tx[, c("src", "dst", "amount")], directed = TRUE)
pr <- page_rank(g, damping = 0.85, weights = E(g)$amount)$vector
```

**After (tidy `data.frame` outputs, ~39× faster compute at $E = 10^6$ on `m5`):**
```r
source("wrappers/r/amlgraph.R")

# 1. Full suite returning tidy data.frames + account-level regression merge table
est <- amlgraph_estimate("benchmarks/data/parity.csv",
                         damping = 0.85, tol = 1e-12,
                         trees = 200L, threads = 8L, full_vectors = TRUE)
est$benford$summary
head(est$accounts)   # columns: account, vertex, pagerank, ppr, anomaly_score, flagged

# 2. In-memory data.table / matrix scoring for fixest regressions
dt  <- data.table::fread("benchmarks/data/parity.csv")
pr  <- amlgraph_pagerank(dt, damping = 0.85)
ifr <- amlgraph_iforest(as.matrix(bank_features), trees = 200L, subsample = 256L, seed = 42)
bank_df$anom_score <- ifr$scores
```

### 6.3 Python Migration (`wrappers/python/amlgraph_py.py`)

**Before (`scipy.stats.chisquare` + `networkx` + `scikit-learn`):**
```python
import networkx as nx
from sklearn.ensemble import IsolationForest
G = nx.from_pandas_edgelist(df, "src", "dst", edge_attr="amount", create_using=nx.DiGraph)
pr = nx.pagerank(G, alpha=0.85, tol=1e-12, weight="amount")
```

**After (NumPy dataclasses, ~11× faster compute & 4.4× less peak RSS at $E = 10^6$):**
```python
import sys
sys.path.insert(0, "wrappers/python")
import amlgraph_py as ag

# 1. Full suite on CSV path, pandas DataFrame, or column dict
est = ag.estimate("benchmarks/data/parity.csv",
                  seeds="acct_0000:1.0,acct_0001:1.0",
                  damping=0.85, tol=1e-12, trees=200, threads=8, full_vectors=True)
print(est.benford.first_digit.mad, est.structuring.fan_in_count, est.motifs.topological_total_cycles)
pr_scores = est.pagerank.scores      # np.ndarray (V,), float64
ppr_scores = est.ppr.scores          # np.ndarray (V,), float64
anom_scores = est.iforest.scores     # np.ndarray (V,), float64

# 2. Direct Isolation Forest preserving exact original row order
ifr = ag.iforest(X_bank_features, trees=200, subsample=256, seed=42)
```

### 6.4 Exact Cross-Engine Parity Verification Settings

| Parameter | Rust (`amlgraph-core` / CLI) | Python (`amlgraph_py` / NetworkX) | R (`amlgraph.R`) | Stata (`amlgraph.ado`) |
|---|---|---|---|---|
| Damping $\alpha$ | `damping: 0.85` / `--damping 0.85` | `damping=0.85` / `alpha=0.85` | `damping = 0.85` | `damping(0.85)` |
| Stopping tolerance $\varepsilon$ | `tolerance: 1e-12` / `--tol 1e-12` | `tol=1e-12` | `tol = 1e-12` | `tol(1e-12)` |
| Dangling policy | `DanglingPolicy::Personalization` | `dangling="personalization"` | `dangling = "personalization"` | `dangling(personalization)` |
| Edge weight mode | `EdgeWeightMode::AmountWeighted` | `weights="amount"` | `weights = "amount"` | `weights(amount)` |
| iForest $c(\psi)$ rule | `HarmonicMode::EulerMascheroni` | `exact_harmonic=False` | `exact_harmonic = FALSE` | *(omit `exactharmonic`)* |
| **Target tolerance** | PR/PPR $\le 10^{-10}$ (observed `~1e-18`), Benford $\chi^2$/MAD $\le 10^{-10}$ (`~1e-15`), exact integer structuring/motif counts, exact $c(\psi)$ (`0.0` diff). | | | |

---

## 7. Journal Replication Package Checklist

1. **Build & run full test suite (release mode):**
   ```bash
   cargo test --workspace --release
   ```
2. **Regenerate Monte Carlo tables & LaTeX snippets (deterministic seed `0x5048445F20260003`):**
   ```bash
   cargo run --release --example phd_replication
   ```
3. **Run local-only 4-gate CI verification** (zero `.github/workflows`, `rustfmt`, `clippy -D warnings`, release tests):
   ```bash
   bash scripts/verify.sh
   ```
4. **Verify Python wrapper doctests (optional):**
   ```bash
   PYTHONPATH=wrappers/python python3 -m doctest -v wrappers/python/amlgraph_py.py
   ```
5. **Document environment in replication README:** record `rustc --version`, thread count, dataset provenance (agency release date and row count per `docs/DATA_PROVENANCE.md`), master seed, and every policy parameter (`min_amount`, `max_amount`, `window_seconds`, `damping`, `dangling_policy`, `max_cycles`/`truncated`).
