# Data Provenance

This document records the exact agency sources, file locations, schemas, and observed record counts of real public empirical datasets used for validation and benchmarking in `amlgraph-rs`. Large CSV files (`> 2 MB`) are never committed to Git; `benchmarks/data/*.csv` is gitignored and read from `$REAL_DATA_DIR` or generated deterministically during verification.

## 1. CMS Open Payments (Primary Empirical Benford & Payment Graph Dataset)

- **Agency Source:** Centers for Medicare & Medicaid Services (CMS), Open Payments Program (U.S. Department of Health and Human Services), Program Year 2025 Research/General Payments extract (`ms5/Seagate/medicare-for-all-evidence/lake/open_payments_multiyear`).
- **Fleet File:** `$REAL_DATA_DIR/cms_open_payments_real.csv` (9.3 MB, gitignored external fleet corpus).
- **Verified Row Count:** `20,000` payment records (checked 2026-12-28).
- **Observed Schema & Summary:**
  - `program_year_col`: `2025`
  - `amount_usd`: `20,000` strictly positive USD amounts (`min = $1.00`, `max = $3,616,305.88`).
  - `manufacturer_id`, `manufacturer_name`: `38` distinct reporting manufacturers (payer nodes).
  - `covered_recipient_profile_id`, `teaching_hospital_id`, `noncovered_recipient_entity_name`: `1,590` distinct recipient entities (payee nodes).
  - `date_of_payment`: payment settlement date (`MM/DD/YYYY`), supporting temporal window analysis.
  - `form_of_payment`, `dispute_status`, `record_id`: payment metadata.
- **Role in `amlgraph-rs`:**
  1. Primary real-world empirical corpus for Benford's Law first-digit ($D_1$), second-digit ($D_2$), and first-two-digit ($D_{12}$) Pearson $\chi^2$, Nigrini MAD, digit-level $Z$-statistic, and Mantissa Arc forensic tests.
  2. Real directed payment multigraph (`manufacturer -> recipient`, edge weight = `amount_usd`) for empirical fan-out structuring and anomaly distribution inspection.

## 2. FDIC Call Reports (Secondary Banking Financial Forensics Dataset)

- **Agency Source:** Federal Deposit Insurance Corporation (FDIC) / FFIEC Consolidated Reports of Condition and Income (Call Reports), quarterly bank financial statements.
- **Fleet File:** `$REAL_DATA_DIR/fdic_call_reports_real.csv` (2.3 MB, gitignored external fleet corpus).
- **Verified Row Count:** `20,000` bank-quarter observations spanning `2006-06-30` to `2026-03-31` across `500` distinct institutions (`idrssd`) (checked 2026-12-28).
- **Observed Numeric Fields:**
  - `total_assets` (`20,000` strictly positive values, thousands of USD)
  - `total_deposits` (`19,245` strictly positive values, thousands of USD)
  - `total_equity`, `total_loans_net`, `nonaccrual_loans`, `loans_90plus_past_due`, `tier1_capital`, `total_rbc_ratio_pct`, `tier1_leverage_ratio_pct`, `net_income`, `interest_income`, `interest_expense`
- **Role in `amlgraph-rs`:**
  1. Banking-domain Benford conformity benchmark (`total_assets`, `total_deposits`) matching Nigrini (2012) accounting forensics use cases.
  2. Real multivariate tabular feature matrix for empirical Liu-Ting-Zhou (2008) Isolation Forest anomaly detection on bank balance-sheet ratios.

## 3. Deterministic Scale & Parity Datasets

To verify algorithmic scaling and exact numerical parity (`1e-10` on PageRank/PPR, exact motif counts, exact Benford $\chi^2$/MAD):

- **Parity Graph Dataset:** Deterministic directed weighted transaction multigraph with $V = 2{,}000$ accounts and $E = 10{,}000$ transactions, planted with known ground-truth fan-in/fan-out structuring rings, bounded cycles ($L \in \{2, 3, 4\}$), and layering chains, verified against independent Python/SciPy/NetworkX reference scripts.
- **Scale Benchmark Dataset:** Deterministic directed weighted transaction multigraph with $V = 100{,}000$ accounts and $E = 1{,}000{,}000$ directed payments, paired with a $T = 200$ tree Isolation Forest ($\psi = 256$) benchmark.
