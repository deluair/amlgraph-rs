# Real Empirical Public-Data Replication & Forensic Diagnostics

Every estimate, count, p-value, centrality vector, structuring alert, and anomaly score in this document was computed directly by the compiled pure-Rust `amlgraph v0.1.0` CLI binary (`dependencies = 0`, `--threads 4`, `--trees 200`) on unmodified U.S. and international federal/agency public datasets from `$REAL_DATA_DIR` (verified `2026-12-29`). No values are simulated, interpolated, or manually edited.

Reproduce this entire report verbatim with:

```bash
cargo build --release
python3 examples/real_data_analysis.py --write-doc docs/EMPIRICAL_RESULTS.md
```

## 1. Agency Provenance & Cross-Agency Benford Overview

| Dataset | Primary Agency | Fleet File (`$REAL_DATA_DIR`) | Observed Vintage | Verified Rows | File Size |
| --- | --- | --- | --- | ---: | ---: |
| **CMS Open Payments** (Primary) | Centers for Medicare & Medicaid Services (U.S. HHS) | `cms_open_payments_real.csv` | PY 2025 (pub. `06/30/2026`) | 20,000 payments | 9.27 MB |
| **FDIC Call Reports** (Secondary) | FDIC / FFIEC Consolidated Reports of Condition & Income | `fdic_call_reports_real.csv` | `2006-06-30` to `2026-03-31` (80Q) | 20,000 bank-qtrs (500 banks) | 2.26 MB |
| **BIS Locational Banking** (Tertiary) | Bank for International Settlements (BIS LBS) | `bis_lbs_real.csv` | `1977-12-31` to `2025-12-31` (193Q) | 15,000 bilateral pos. (14,999 > 0) | 1.61 MB |

### Table 1: Cross-Agency Benford Conformity Summary (Live Rust `amlgraph` Output)

| Agency Series | N Valid | D1 Chi2 | D1 p-val | D1 MAD | D1 Nigrini Class | D2 MAD | D12 MAD | OOM |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| CMS Open Payments (`amount_usd`) | 20,000 | 372.84 | 1.20e-75 | 0.011542 | Acceptable conformity | 0.023464 | 0.003359 | 6.56 |
| FDIC Call Reports (`total_assets`) | 20,000 | 163.27 | 3.32e-31 | 0.008880 | Acceptable conformity | 0.002136 | 0.001092 | 6.55 |
| BIS LBS Cross-Border (`value`, $M) | 14,999 | 36.18 | 1.62e-05 | 0.004216 | Close conformity | 0.015427 | 0.001972 | 8.85 |

## 2. Primary Empirical Study: CMS Open Payments (PY 2025 Research Payments)

- **Source & Scope:** HHS/CMS Open Payments Program Year 2025 research-payment extract (`ms5/Seagate/medicare-for-all-evidence/lake/open_payments_multiyear`, published `06/30/2026`). Contains **20,000** strictly positive USD payments (`min = $1.00`, `median = $1,623.60`, `mean = $6,774.49`, `max = $3,616,305.88`, total volume **$135,489,828.62**) spanning `2025-01-01` to `2025-12-31`.
- **Directed Payment Graph:** **1,628** accounts (38 reporting pharmaceutical/device manufacturers $\to$ 1,590 dangling recipient hospitals, research entities, and physicians), **20,000** directed weighted edges, `0` self-loops. Full end-to-end Rust `estimate` compute time: **12.10 ms** (CSV load: `29.24 ms`).
- **Round-Number & Fee-Schedule Footprint:** **15,505** (77.53%) payments are exact whole-dollar amounts, **2,802** (14.01%) are exact multiples of `$100`, **1,301** (6.50%) are exact multiples of `$500`, and **644** (3.22%) are exact multiples of `$1,000`.

### Table 2A: CMS Open Payments Full First-Digit ($D_1$) & Second-Digit ($D_2$) Forensics

| Digit | Observed | Expected | Obs % | Exp % | Dev (pp) | Abs(Z) | Z p-val |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 = 1 | 6,195 | 6,020.60 | 30.98% | 30.10% | +0.87 pp | 2.68 | 0.0073 |
| D1 = 2 | 3,770 | 3,521.83 | 18.85% | 17.61% | +1.24 pp | 4.60 | 4.27e-06 |
| D1 = 3 | 2,375 | 2,498.77 | 11.88% | 12.49% | -0.62 pp | 2.64 | 0.0084 |
| D1 = 4 | 1,493 | 1,938.20 | 7.46% | 9.69% | -2.23 pp | 10.63 | 2.18e-26 |
| D1 = 5 | 2,033 | 1,583.62 | 10.17% | 7.92% | +2.25 pp | 11.75 | 6.68e-32 |
| D1 = 6 | 1,015 | 1,338.94 | 5.08% | 6.69% | -1.62 pp | 9.15 | 5.66e-20 |
| D1 = 7 | 1,014 | 1,159.84 | 5.07% | 5.80% | -0.73 pp | 4.40 | 1.10e-05 |
| D1 = 8 | 1,071 | 1,023.05 | 5.36% | 5.12% | +0.24 pp | 1.52 | 0.1278 |
| D1 = 9 | 1,034 | 915.15 | 5.17% | 4.58% | +0.59 pp | 4.00 | 6.20e-05 |

*$D_1$ omnibus:* $\chi^2(8) = 372.84$ ($p = 1.20e-75$), $G = 378.16$, $\mathrm{MAD} = 0.011542$ (**Acceptable conformity**). *Mantissa Arc:* $L_2 = 0.001278$ ($p = 7.91e-12$), $\bar{m} = 0.4872$ (Benford theory: `0.5000`), $s_m^2 = 0.0855$ (theory: `0.0833`).

| Second Digit | Observed | Expected | Obs % | Exp % | Dev (pp) | Abs(Z) | Z p-val |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D2 = 0 | 3,354 | 2,393.59 | 16.77% | 11.97% | +4.80 pp | 20.91 | 4.20e-97 |
| D2 = 1 | 1,900 | 2,277.80 | 9.50% | 11.39% | -1.89 pp | 8.40 | 4.53e-17 |
| D2 = 2 | 2,536 | 2,176.43 | 12.68% | 10.88% | +1.80 pp | 8.15 | 3.55e-16 |
| D2 = 3 | 1,638 | 2,086.59 | 8.19% | 10.43% | -2.24 pp | 10.37 | 3.57e-25 |
| D2 = 4 | 1,786 | 2,006.16 | 8.93% | 10.03% | -1.10 pp | 5.17 | 2.34e-07 |
| D2 = 5 | 2,960 | 1,933.54 | 14.80% | 9.67% | +5.13 pp | 24.55 | 4.46e-133 |
| D2 = 6 | 1,793 | 1,867.49 | 8.96% | 9.34% | -0.37 pp | 1.80 | 0.0721 |
| D2 = 7 | 1,462 | 1,807.04 | 7.31% | 9.04% | -1.73 pp | 8.50 | 1.93e-17 |
| D2 = 8 | 1,352 | 1,751.40 | 6.76% | 8.76% | -2.00 pp | 9.98 | 1.89e-23 |
| D2 = 9 | 1,219 | 1,699.95 | 6.09% | 8.50% | -2.40 pp | 12.18 | 3.88e-34 |

*$D_2$ omnibus:* $\chi^2(9) = 1,468.95$ ($p = 9.75e-311$), $\mathrm{MAD} = 0.023464$ (**Nonconformity**). Excess mass concentrates sharply on `D2 = 5` (`+5.13 pp`, $Z = 24.55$) and `D2 = 0` (`+4.80 pp`, $Z = 20.91$), reflecting fixed clinical-trial unit payments.

### Table 2B: Top-10 First-Two-Digit ($D_{12}$) Spikes & Forensic Payment-Schedule Attribution

| D12 | Observed | Expected | Obs % | Exp % | Dev (pp) | Abs(Z) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 55 | 664 | 156.51 | 3.32% | 0.78% | +2.54 pp | 40.69 |
| 92 | 254 | 93.90 | 1.27% | 0.47% | +0.80 pp | 16.51 |
| 50 | 362 | 172.00 | 1.81% | 0.86% | +0.95 pp | 14.51 |
| 20 | 689 | 423.79 | 3.45% | 2.12% | +1.33 pp | 13.00 |
| 15 | 834 | 560.57 | 4.17% | 2.80% | +1.37 pp | 11.69 |
| 25 | 536 | 340.67 | 2.68% | 1.70% | +0.98 pp | 10.65 |
| 80 | 211 | 107.90 | 1.05% | 0.54% | +0.52 pp | 9.90 |
| 16 | 745 | 526.58 | 3.72% | 2.63% | +1.09 pp | 9.62 |
| 75 | 215 | 115.05 | 1.07% | 0.58% | +0.50 pp | 9.30 |
| 12 | 900 | 695.24 | 4.50% | 3.48% | +1.02 pp | 7.88 |

**Exact Number-Duplication Forensic Attribution (Nigrini 2012):** Cross-checking the top $D_{12}$ spikes against raw payment records isolates the exact fixed-fee clinical-trial schedules driving `D12` nonconformity ($\chi^2(89) = 4,028.17$, $\mathrm{MAD} = 0.003359$):

| Exact Amount | Occurrences | Share | Primary Manufacturer | Primary Study (Hits) |
| ---: | ---: | ---: | --- | --- |
| $55.50 | 448 | 2.24% | Mentor Worldwide LLC | A Study of the Safety and Effectiveness of the Me... (448) |
| $200.00 | 268 | 1.34% | Mentor Worldwide LLC | A Study of the Safety and Effectiveness of the Me... (228) |
| $16.67 | 267 | 1.33% | Janssen Scientific Affairs, LLC | MYLUNG Consortium Part 3: Observational Study (MY... (153) |
| $1,000.00 | 178 | 0.89% | Janssen Research & Development, LLC | A Study of Vaccination With 9valent Extraintestin... (16) |
| $500.00 | 173 | 0.86% | Mentor Worldwide LLC | A Study of the Safety and Effectiveness of the Me... (23) |
| $922.19 | 166 | 0.83% | Mentor Worldwide LLC | A Study of the Safety and Effectiveness of the Me... (166) |
| $1,500.00 | 157 | 0.79% | Biosense Webster, Inc. | Safety and Effectiveness Evaluation of the THERMO... (9) |
| $2,499.00 | 139 | 0.69% | Mentor Worldwide LLC | A Study of the Safety and Effectiveness of the Me... (138) |

Notably, **100% of the 448 `$55.50` payments** (`D12 = 55`, $Z = 40.69$), **100% of the 166 `$922.19` payments** (`D12 = 92`, $Z = 16.51$), and **138 of 139 `$2,499.00` payments** (precisely $1 below `$2,500`) originate from a single Mentor Worldwide LLC post-approval breast-implant study, while all **267 `$16.67` payments** (`D12 = 16`, $Z = 9.62$) originate from Janssen Scientific Affairs' MYLUNG Consortium studies.

### Table 2C: CMS Open Payments Subgroup Benford Decomposition (`amlgraph benford`)

| Subgroup | N | D1 Chi2 | D1 MAD | D1 Nigrini Class | D2 MAD | D12 MAD |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Full Sample (All PY 2025) | 20,000 | 372.84 | 0.011542 | Acceptable conformity | 0.023464 | 0.003359 |
| Cash or Cash Equivalent | 19,754 | 376.10 | 0.011817 | Acceptable conformity | 0.023635 | 0.003395 |
| In-Kind Items & Services | 246 | 89.37 | 0.042704 | Nonconformity | 0.046344 | 0.010019 |
| Non-Covered Recipient Entity | 14,604 | 153.77 | 0.009792 | Acceptable conformity | 0.018750 | 0.002940 |
| Covered Teaching Hospital | 4,969 | 418.60 | 0.017763 | Nonconformity | 0.031110 | 0.004674 |
| Covered Physician | 412 | 303.56 | 0.060356 | Nonconformity | 0.103411 | 0.015017 |
| Janssen R&D (Top Sponsor) | 10,860 | 95.56 | 0.007774 | Acceptable conformity | 0.013123 | 0.002532 |
| Mentor Worldwide LLC | 2,912 | 1,779.16 | 0.063221 | Nonconformity | 0.066558 | 0.011411 |
| Excl. Mentor Worldwide LLC | 17,088 | 120.07 | 0.007971 | Acceptable conformity | 0.016231 | 0.002613 |

**Subgroup Attribution Takeaway:** Excluding the single sponsor `Mentor Worldwide LLC` ($N = 2,912$, $D_1\ \chi^2 = 1,779.16$, $D_1\ \mathrm{MAD} = 0.063221$) cuts overall sample $D_1\ \chi^2$ by **67.8%** (`372.84` $\to$ `120.07`) and reduces $D_1\ \mathrm{MAD}$ from `0.011542` to `0.007971` (and $D_2\ \mathrm{MAD}$ from `0.023464` to `0.016231`).

### Table 2D: Exact $O(V+E)$ Structuring Alerts Near the $10,000 BSA CTR Threshold

Scanning **609** sub-CTR band payments (`[$8,000, $10,000)`) across 24-hour rolling windows (`min_tx = 3`, `min_cp = 2`, `min_agg = $10,000`) yields **7 fan-out alerts** and **0 fan-in alerts**. Because the CMS ledger is strictly bipartite (manufacturers $\to$ recipients), topological cycles (`0`) and layering chains (`0`) are identically zero.

| Account ID | Manufacturer Name | Tx | CP | Window Volume | Mean Amt | Intensity | All Band Tx | Peak Window (UTC) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| mfg_100000005592 | Janssen Research & Development, LLC | 21 | 20 | $183,646.20 | $8,745.06 | 12.0028 | 281 | 2025-02-19 .. 2025-02-20 |
| mfg_100000005397 | Johnson & Johnson Vision Care, Inc. | 10 | 10 | $89,890.00 | $8,989.00 | 6.7170 | 33 | 2025-01-29 .. 2025-01-29 |
| mfg_100000191758 | Shockwave Medical, Inc | 4 | 4 | $35,326.57 | $8,831.64 | 2.5008 | 7 | 2025-10-16 .. 2025-10-16 |
| mfg_100000005693 | Biosense Webster, Inc. | 4 | 4 | $34,828.00 | $8,707.00 | 2.3570 | 14 | 2025-09-08 .. 2025-09-08 |
| mfg_100000010472 | Mentor Worldwide LLC | 4 | 4 | $34,684.00 | $8,671.00 | 2.3160 | 4 | 2025-02-27 .. 2025-02-28 |
| mfg_100000866821 | Organon Llc | 3 | 3 | $27,409.94 | $9,136.65 | 2.1494 | 3 | 2025-09-03 .. 2025-09-03 |
| mfg_100000005706 | Medical Device Business Services, Inc. | 3 | 2 | $25,641.00 | $8,547.00 | 1.0885 | 3 | 2025-03-19 .. 2025-03-19 |

**BSA Surveillance Calibration Sensitivity (`amlgraph structuring --timestamp timestamp`):**

| Amount Band | Rolling Window | Band Edges | Fan-In Alerts | Fan-Out Alerts | Max Intensity |
| --- | --- | ---: | ---: | ---: | ---: |
| [$8,000, $10,000) | 24h (Baseline) | 609 | 0 | 7 | 12.0028 |
| [$8,500, $10,000) | 24h | 421 | 0 | 2 | 8.1515 |
| [$9,000, $10,000) | 24h | 248 | 0 | 2 | 6.4654 |
| [$9,500, $10,000) | 24h | 116 | 0 | 1 | 4.8014 |
| [$8,000, $10,000) | 72h (3d) | 609 | 0 | 8 | 14.9140 |
| [$8,000, $10,000) | 168h (7d) | 609 | 0 | 8 | 15.2164 |
| [$8,000, $10,000) | 720h (30d) | 609 | 1 | 12 | 35.2913 |

**Economic Interpretation:** Every flagged entity above is a major clinical-trial sponsor executing legitimate same-day batch site reimbursements that happen to fall in `[$8,000, $10,000)`. Tightening the lower floor from `$8,000` to `$8,500` cuts fan-out alerts by **71.4%** (7 $\to$ 2), empirically demonstrating the batch-disbursement false-positive trade-off analyzed in [`docs/PHD_GUIDE.md`](PHD_GUIDE.md) and [`examples/phd_replication.rs`](../examples/phd_replication.rs).

### Table 2E: CMS Payment Graph Centrality (PageRank / PPR) & 16-Feature Isolation Forest

- **PageRank:** converged in `8` iterations (residual $L_1 = 3.49e-14$, Banach bound $= 1.98e-13$, dangling mass $= 0.9771$).
- **Personalized PageRank (PPR):** seeded automatically on top-3 structuring hubs (Janssen Research & Development, LLC ($w=12.00$), Johnson & Johnson Vision Care, Inc. ($w=6.72$), Shockwave Medical, Inc ($w=2.50$)); converged in `175` iterations (Banach bound $= 5.04e-12$).
- **16-Feature Isolation Forest:** $N = 1,628$ accounts, $T = 200$ trees, $\psi = 256$, $c(\psi) = 10.244771$, mean score $= 0.4261$ ($\text{SD} = 0.0664$), **51** accounts flagged at threshold `0.60`.

**Top-8 Recipient Institutions by Amount-Weighted PageRank:**

| Rank | Account Key | Institution / Recipient | PageRank Score |
| ---: | --- | --- | ---: |
| #1 | hosp_15820 | Langley Porter Psychiatric Hospital | 0.001637 |
| #2 | ent_Duke University | Duke University | 0.001374 |
| #3 | hosp_16678 | Cleveland Clinic Hospital | 0.001328 |
| #4 | hosp_16364 | Univ Of Missouri Health Care | 0.001121 |
| #5 | ent_Yale Univ | Yale Univ | 0.001120 |
| #6 | ent_Reagents of the University of Minnesota | Reagents of the University of Minnesota | 0.001114 |
| #7 | prof_2784016 | prof_2784016 | 0.001114 |
| #8 | ent_Ottawa Hospital Research Institute | Ottawa Hospital Research Institute | 0.001072 |

**Top-10 Accounts by 16-Feature Isolation Forest Anomaly Score:**

| Rank | Account Key | Entity Name | Anomaly Score | Mean Path E[h(x)] |
| ---: | --- | --- | ---: | ---: |
| #1 | mfg_100000005592 | Janssen Research & Development, LLC | 0.805951 | 3.1885 |
| #2 | mfg_100000005397 | Johnson & Johnson Vision Care, Inc. | 0.794581 | 3.3985 |
| #3 | mfg_100000005693 | Biosense Webster, Inc. | 0.786127 | 3.5566 |
| #4 | mfg_100000010472 | Mentor Worldwide LLC | 0.777749 | 3.7150 |
| #5 | mfg_100000191758 | Shockwave Medical, Inc | 0.775900 | 3.7502 |
| #6 | mfg_100000866821 | Organon Llc | 0.759502 | 4.0659 |
| #7 | mfg_100000005706 | Medical Device Business Services, Inc. | 0.753870 | 4.1759 |
| #8 | mfg_100000010755 | Siemens Medical Solutions USA, Inc. | 0.746510 | 4.3209 |
| #9 | mfg_100000005611 | Synthes USA Products LLC | 0.739495 | 4.4604 |
| #10 | mfg_100000000332 | Janssen Scientific Affairs, LLC | 0.734486 | 4.5609 |

## 3. Secondary Banking Forensics Study: FDIC/FFIEC Call Reports (2006–2026)

- **Source & Scope:** FDIC / FFIEC Consolidated Reports of Condition and Income (`fdic_call_reports_real.csv`), **20,000** quarterly filings across **500** distinct U.S. banks spanning `2006-06-30` through `2026-03-31` (80 quarters). Full Rust `estimate` compute: Benford `1.46 ms`, iForest fit `3.06 ms`, iForest score `18.10 ms`.

### Table 3A: Multi-Variable FDIC Benford Audit — Nigrini's (2012) Excess-Power Contrast

| Call Report Field | N Valid | D1 Chi2 | D1 p-val | D1 MAD | D1 Class | D2 MAD | D2 Class | D12 MAD | D12 Class |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | --- |
| Total Assets ($K) | 20,000 | 163.27 | 3.32e-31 | 0.008880 | Acceptable conformity | 0.002136 | Close conformity | 0.001092 | Close conformity |
| Total Deposits ($K) | 19,245 | 175.12 | 1.09e-33 | 0.009279 | Acceptable conformity | 0.002439 | Close conformity | 0.001120 | Close conformity |
| Net Loans ($K) | 18,935 | 259.84 | 1.41e-51 | 0.009334 | Acceptable conformity | 0.002049 | Close conformity | 0.001176 | Close conformity |
| Tier 1 Capital ($K) | 19,989 | 620.16 | 1.08e-128 | 0.018407 | Nonconformity | 0.001244 | Close conformity | 0.001893 | Marginally acceptable conformity |
| Interest Income ($K) | 19,927 | 28.05 | 0.0005 | 0.003639 | Close conformity | 0.002662 | Close conformity | 0.000762 | Close conformity |
| Interest Expense ($K) | 19,172 | 7.97 | 0.4363 | 0.001654 | Close conformity | 0.003720 | Close conformity | 0.000716 | Close conformity |

**Forensic Findings:** Five of six core banking lines (`total_assets`, `total_deposits`, `total_loans_net`, `interest_income`, `interest_expense`) achieve **Close** or **Acceptable** conformity across $D_1$, $D_2$, and $D_{12}$—with `interest_expense` passing even Pearson $\chi^2$ at $N = 19,172$! By contrast, `total_assets` ($\chi^2 = 163.27, p = 3.32 \times 10^{-31}$) illustrates Nigrini's (2012) excess-power problem: at $N = 20,000$, Pearson $\chi^2$ rejects overwhelmingly despite scale-invariant MAD confirming Close/Acceptable conformity. Only `tier1_capital` shows genuine $D_1$ Nonconformity (`MAD = 0.018407`), driven by a +6.05 pp surplus of leading digit `1` (`36.15%` observed vs. `30.10%` expected, $Z = 18.63$) around `$10M–$19.9M` community-bank chartering capital floors.

### Table 3B: Dual FDIC Isolation Forest — Raw Balance-Sheet Levels vs. Scale-Invariant Ratios

On raw 10-variable balance-sheet levels ($N = 18,524$ complete bank-quarters, `flagged = 602`, mean score $= 0.3660$), Isolation Forest isolates sheer institutional scale—ranking **First Republic Bank (CA)** (#1 at `2022-12-31`, `$212.64B`, score `0.8652`; and its final pre-failure `2023-03-31` filing, `$232.94B`, score `0.8617`, weeks before FDIC receivership on May 1, 2023) at the top because it is the largest institution in this 500-bank sample. Normalizing to 7 **scale-invariant prudential ratios** (`rbc_pct`, `lev_pct`, `loans/assets`, `deposits/assets`, `equity/assets`, `ROA%`, `net interest spread%`; $N = 18,524$, `flagged = 768`, mean score $= 0.4052$) instead surfaces specialized trust charters, extreme capitalization outliers, and deep negative-ROA stress episodes:

**Panel A — Raw 10-Variable Balance-Sheet Levels (`amlgraph estimate`):**

| Rank | Institution (State) | Report Date | Total Assets | Total RBC | Net Income | iForest Score |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| #1 | FIRST REPUBLIC BANK (CA) | 2022-12-31 | $212.64B | 12.60% | $1,665.6M | 0.865204 |
| #2 | FIRST REPUBLIC BANK (CA) | 2019-12-31 | $116.26B | 12.73% | $930.3M | 0.864327 |
| #3 | FIRST REPUBLIC BANK (CA) | 2020-12-31 | $142.50B | 12.55% | $1,064.2M | 0.863742 |
| #4 | FIRST REPUBLIC BANK (CA) | 2022-09-30 | $205.11B | 12.81% | $1,279.4M | 0.862574 |
| #5 | FIRST REPUBLIC BANK (CA) | 2019-09-30 | $111.03B | 12.61% | $684.0M | 0.861699 |
| #6 | FIRST REPUBLIC BANK (CA) | 2023-03-31 | $232.94B | 12.71% | $269.1M | 0.861699 |

**Panel B — Scale-Invariant 7-Ratio Prudential Panel (`amlgraph iforest`):**

| Rank | Institution (State) | Report Date | Assets ($M) | Total RBC | Tier1 Lev | ROA | iForest Score |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| #1 | PLANTE MORAN TRUST, NATIONAL ASSOCIATION (MI) | 2025-12-31 | $19.4M | 15,956.8% | 75.5% | +23.98% | 0.751093 |
| #2 | EVERGREEN INTERNATIONAL BANK (CA) | 2012-12-31 | $22.5M | 1,667.5% | 31.8% | -10.01% | 0.748526 |
| #3 | PLANTE MORAN TRUST, NATIONAL ASSOCIATION (MI) | 2024-12-31 | $18.4M | 13,681.1% | 78.4% | +16.15% | 0.746964 |
| #4 | WATERFALL BANK (FL) | 2021-09-30 | $65.5M | 1,364.6% | 758.7% | -1.24% | 0.731207 |
| #5 | PLANTE MORAN TRUST, NATIONAL ASSOCIATION (MI) | 2025-09-30 | $22.1M | 16,372.5% | 84.8% | +15.15% | 0.730963 |
| #6 | PLANTE MORAN TRUST, NATIONAL ASSOCIATION (MI) | 2024-09-30 | $19.6M | 6,366.7% | 82.7% | +9.92% | 0.726954 |
| #7 | ESCROW BANK USA (UT) | 2008-12-31 | $1.9M | 423.6% | 15.8% | +2172.00% | 0.724445 |
| #8 | ADP TRUST COMPANY NATIONAL ASSOCIATION (DE) | 2024-09-30 | $48.4M | 937.9% | 99.3% | +39.33% | 0.724082 |

## 4. Tertiary Cross-Border Network Study: BIS Locational Banking Statistics (1977–2025)

- **Source & Scope:** Bank for International Settlements Locational Banking Statistics (`bis_lbs_real.csv`), **15,000** quarterly bilateral cross-border positions (`1977-12-31` to `2025-12-31`, 14,999 strictly positive values in USD millions, 1 zero excluded) from Switzerland (`CHE`, 14,486 rows), Singapore (`SGP`, 169 rows), Spain (`ESP`, 345 rows) to **100** ISO3 counterparty jurisdictions (plus 1,005 BIS aggregate/unallocated/historical rows with blank `cp_iso3`, such as `5J` All countries and `1C` International organisations).
- **Benford Conformity:** $D_1$ achieves **Close conformity** (`MAD = 0.004216`, $\chi^2 = 36.18$, $p = 1.62e-05$), while $D_2$ flags Nonconformity (`MAD = 0.015427`) due to coarse institutional reporting/rounding in USD millions; Mantissa Arc $L_2 = 0.000476$, $\mathrm{OOM} = 8.85$.
- **Amount-Weighted Cross-Border PageRank:** Excluding the 1,005 aggregate/unallocated rows yields $V = 101$ distinct ISO3 jurisdictions and $E = 13,995$ directed positive bilateral edges; PageRank converged in `7` iterations (Banach error bound $= 4.07e-13$):

| Rank | ISO3 | Jurisdiction | Amount-Weighted PageRank |
| ---: | --- | --- | ---: |
| #1 | VGB | British Virgin Islands | 0.014251 |
| #2 | GBR | United Kingdom | 0.012603 |
| #3 | VEN | Venezuela | 0.011291 |
| #4 | ZAF | South Africa | 0.010789 |
| #5 | VNM | Vietnam | 0.010765 |
| #6 | FRA | France | 0.010571 |
| #7 | DEU | Germany | 0.010539 |
| #8 | ITA | Italy | 0.010146 |
| #9 | BHS | The Bahamas | 0.010059 |
| #10 | GGY | Guernsey | 0.010029 |

## 5. Reproducibility & Repository Hygiene

- **Zero large CSVs committed:** Large empirical extracts (`> 1 MB`) are read exclusively from `$REAL_DATA_DIR`; `benchmarks/data/*.csv` remains gitignored.
- **Compiled Rust binary verified:** `amlgraph` (`amlgraph v0.1.0`, 0 external crate dependencies, `#![forbid(unsafe_code)]`).
- **Local CI parity:** Verified via `bash scripts/verify.sh` (`cargo fmt`, `cargo clippy -D warnings`, `cargo test --workspace --release`, zero `.github/workflows` files).
