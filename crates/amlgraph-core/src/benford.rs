//! Benford's Law forensic conformity tests: First-Digit ($D_1$), Second-Digit ($D_2$),
//! First-Two-Digits ($D_{12}$), Pearson $\chi^2$, Nigrini MAD, digit $Z$-statistics,
//! and Mantissa Arc Test.
//!
//! Reference: `docs/MATH_SPEC.md`, Section 5; Nigrini (2012).

use std::fmt::{self, Write as _};
use std::thread;

use crate::error::{AmlgraphError, Result};
use crate::linalg::{chi2_survival_pvalue, normal_two_sided_pvalue, NeumaierSum, WelfordStats};

/// Fixed chunk size for thread-invariant parallel Benford reductions.
const BENFORD_PARALLEL_CHUNK: usize = 16_384;

/// Exact theoretical Benford $D_1$ probabilities $\log_{10}(1 + 1/d)$ for $d = 1\dots 9$.
const EXPECTED_D1_PROBS: [f64; 9] = [
    std::f64::consts::LOG10_2, // d = 1
    0.176_091_259_055_681_24,  // d = 2
    0.124_938_736_608_299_92,  // d = 3 (exact IEEE-754 log10(1 + 1/3))
    0.096_910_013_008_056_42,  // d = 4
    0.079_181_246_047_624_82,  // d = 5
    0.066_946_789_630_613_22,  // d = 6
    0.057_991_946_977_686_73,  // d = 7
    0.051_152_522_447_381_29,  // d = 8
    0.045_757_490_560_675_14,  // d = 9
];

/// Exact powers $10^k$ for $k \in 0\dots 22$ (all exact in 53-bit IEEE-754 binary64).
const EXACT_POW10: [f64; 23] = [
    1.0, 1.0e1, 1.0e2, 1.0e3, 1.0e4, 1.0e5, 1.0e6, 1.0e7, 1.0e8, 1.0e9, 1.0e10, 1.0e11, 1.0e12,
    1.0e13, 1.0e14, 1.0e15, 1.0e16, 1.0e17, 1.0e18, 1.0e19, 1.0e20, 1.0e21, 1.0e22,
];

/// Benford significant-digit test family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BenfordTestKind {
    /// First significant digit $D_1 \in \{1, \dots, 9\}$ ($K = 9, \nu = 8$).
    FirstDigit,
    /// Second significant digit $D_2 \in \{0, \dots, 9\}$ ($K = 10, \nu = 9$).
    SecondDigit,
    /// First two significant digits $D_{12} \in \{10, \dots, 99\}$ ($K = 90, \nu = 89$).
    FirstTwoDigits,
}

impl BenfordTestKind {
    /// Returns the number of digit bins $K$.
    #[inline]
    pub const fn num_bins(self) -> usize {
        match self {
            Self::FirstDigit => 9,
            Self::SecondDigit => 10,
            Self::FirstTwoDigits => 90,
        }
    }

    /// Returns the chi-square degrees of freedom $\nu = K - 1$.
    #[inline]
    pub const fn degrees_of_freedom(self) -> usize {
        self.num_bins() - 1
    }
}

/// Nigrini (2012, Table 7.1) Mean Absolute Deviation (MAD) conformity classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConformityLevel {
    /// Close conformity to Benford's Law.
    Close,
    /// Acceptable conformity to Benford's Law.
    Acceptable,
    /// Marginally acceptable conformity; warrants targeted inspection.
    MarginallyAcceptable,
    /// Nonconformity; elevated forensic fraud / structuring indicator.
    Nonconformity,
}

impl ConformityLevel {
    /// Classifies an observed MAD value strictly according to Nigrini (2012, Table 7.1).
    pub fn classify_mad(kind: BenfordTestKind, mad: f64) -> Self {
        let (close_max, accept_max, marginal_max) = match kind {
            BenfordTestKind::FirstDigit => (0.0060, 0.0120, 0.0150),
            BenfordTestKind::SecondDigit => (0.0080, 0.0100, 0.0120),
            BenfordTestKind::FirstTwoDigits => (0.0012, 0.0018, 0.0022),
        };
        if mad <= close_max {
            Self::Close
        } else if mad <= accept_max {
            Self::Acceptable
        } else if mad <= marginal_max {
            Self::MarginallyAcceptable
        } else {
            Self::Nonconformity
        }
    }
}

impl fmt::Display for ConformityLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Close => write!(f, "Close conformity"),
            Self::Acceptable => write!(f, "Acceptable conformity"),
            Self::MarginallyAcceptable => write!(f, "Marginally acceptable conformity"),
            Self::Nonconformity => write!(f, "Nonconformity"),
        }
    }
}

/// Filtering and scope options for Benford forensic analysis.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BenfordConfig {
    /// When `true`, negative values are transformed via $|x|$; when `false` (default), excluded.
    pub use_absolute_value: bool,
    /// Optional minimum strictly positive magnitude threshold (e.g. `Some(10.0)` per Nigrini 2012 Ch. 4).
    pub min_value: Option<f64>,
}

impl BenfordConfig {
    /// Validates configuration constraints.
    pub fn validate(&self) -> Result<()> {
        if let Some(min_v) = self.min_value {
            if !min_v.is_finite() || min_v <= 0.0 {
                return Err(AmlgraphError::invalid_param(
                    "min_value",
                    "when set, min_value must be finite and strictly positive",
                ));
            }
        }
        Ok(())
    }
}

/// Digit-level observed, expected, and continuity-corrected $Z$-statistic diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DigitStat {
    /// Digit value (`1..=9`, `0..=9`, or `10..=99`).
    pub digit: u8,
    /// Observed count $O_d$.
    pub observed_count: u64,
    /// Expected count $E_d = N p_d$.
    pub expected_count: f64,
    /// Observed proportion $\hat{p}_d = O_d / N$.
    pub observed_prop: f64,
    /// Theoretical Benford probability $p_d$.
    pub expected_prop: f64,
    /// Signed excess proportion $\hat{p}_d - p_d$.
    pub deviation: f64,
    /// Continuity-corrected Nigrini (2012, Eq. 7.2) $Z$-statistic.
    pub z_statistic: f64,
    /// Two-sided standard normal p-value for `z_statistic`.
    pub z_pvalue: f64,
}

/// Complete forensic test result for one Benford digit test ($D_1$, $D_2$, or $D_{12}$).
#[derive(Debug, Clone, PartialEq)]
pub struct BenfordTestResult {
    /// Test kind ($D_1$, $D_2$, or $D_{12}$).
    pub kind: BenfordTestKind,
    /// Number of valid observations $N$.
    pub n_valid: u64,
    /// Exact chi-square degrees of freedom $\nu = K - 1$.
    pub degrees_of_freedom: usize,
    /// Pearson's $\chi^2$ goodness-of-fit statistic.
    pub chi2_stat: f64,
    /// Exact upper-tail $\chi^2$ p-value $Q(\nu / 2, \chi^2 / 2)$.
    pub chi2_pvalue: f64,
    /// Log-likelihood ratio ($G$-test) statistic.
    pub g_stat: f64,
    /// Exact upper-tail $G$-test p-value $Q(\nu / 2, G / 2)$.
    pub g_pvalue: f64,
    /// Nigrini Mean Absolute Deviation $\mathrm{MAD} = \frac{1}{K}\sum_d |\hat{p}_d - p_d|$.
    pub mad: f64,
    /// Nigrini (2012, Table 7.1) conformity verdict.
    pub conformity: ConformityLevel,
    /// Per-digit statistics ordered ascending by digit value.
    pub digits: Vec<DigitStat>,
}

/// Mantissa Arc Test and scale-span diagnostics (Alexander 2009; Nigrini 2012 Ch. 5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MantissaArcResult {
    /// Number of valid observations $N$.
    pub n_valid: u64,
    /// Mean cosine $\bar{C} = \frac{1}{N}\sum \cos(2\pi m_i)$.
    pub mean_cos: f64,
    /// Mean sine $\bar{S} = \frac{1}{N}\sum \sin(2\pi m_i)$.
    pub mean_sin: f64,
    /// Squared mean vector length $L_2 = \bar{C}^2 + \bar{S}^2$.
    pub l2_stat: f64,
    /// Asymptotic Rayleigh p-value $\exp(-N L_2)$.
    pub rayleigh_pvalue: f64,
    /// Sample mean of mantissas $m_i \in [0, 1)$ (Benford theoretical: `0.5`).
    pub mean_mantissa: f64,
    /// Unbiased sample variance of mantissas (Benford theoretical: `1/12 ≈ 0.083333`).
    pub variance_mantissa: f64,
    /// Order-of-magnitude span $\log_{10}(\max x / \min x)$.
    pub order_of_magnitude: f64,
}

/// Full forensic suite combining $D_1$, $D_2$, $D_{12}$, and Mantissa Arc diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct BenfordSuiteReport {
    /// Total input slice length.
    pub total_input: usize,
    /// Valid observations included in the tests.
    pub used_count: usize,
    /// Excluded `NaN` / `±Inf` observations.
    pub excluded_non_finite: usize,
    /// Excluded zero or negative observations (when `use_absolute_value == false`).
    pub excluded_non_positive: usize,
    /// Excluded positive observations strictly below `min_value`.
    pub excluded_below_min: usize,
    /// First-digit ($D_1$) conformity result.
    pub first_digit: BenfordTestResult,
    /// Second-digit ($D_2$) conformity result.
    pub second_digit: BenfordTestResult,
    /// First-two-digits ($D_{12}$) conformity result.
    pub first_two_digits: BenfordTestResult,
    /// Mantissa Arc and scale-span diagnostics.
    pub mantissa_arc: MantissaArcResult,
}

/// Exact Benford's Law forensic analyzer.
#[derive(Debug, Clone, Copy, Default)]
pub struct BenfordAnalyzer;

impl BenfordAnalyzer {
    /// Returns the exact theoretical Benford probability $p(d)$ for a given test and digit.
    pub fn expected_prob(kind: BenfordTestKind, digit: u8) -> Result<f64> {
        match kind {
            BenfordTestKind::FirstDigit => {
                if !(1..=9).contains(&digit) {
                    return Err(AmlgraphError::invalid_param(
                        "digit",
                        "FirstDigit requires digit in 1..=9",
                    ));
                }
                Ok((1.0 + 1.0 / f64::from(digit)).log10())
            }
            BenfordTestKind::SecondDigit => {
                if digit > 9 {
                    return Err(AmlgraphError::invalid_param(
                        "digit",
                        "SecondDigit requires digit in 0..=9",
                    ));
                }
                let mut acc = NeumaierSum::new();
                for k in 1_u8..=9_u8 {
                    let d12 = f64::from(10 * k + digit);
                    acc.add((1.0 + 1.0 / d12).log10());
                }
                Ok(acc.total())
            }
            BenfordTestKind::FirstTwoDigits => {
                if !(10..=99).contains(&digit) {
                    return Err(AmlgraphError::invalid_param(
                        "digit",
                        "FirstTwoDigits requires digit in 10..=99",
                    ));
                }
                Ok((1.0 + 1.0 / f64::from(digit)).log10())
            }
        }
    }

    /// Runs the full Benford forensic suite ($D_1$, $D_2$, $D_{12}$, and Mantissa Arc Test).
    pub fn analyze_suite(values: &[f64], config: &BenfordConfig) -> Result<BenfordSuiteReport> {
        Self::analyze_suite_with_threads(values, config, 0)
    }

    /// Runs the full Benford forensic suite in parallel across `num_threads` (`0` = auto)
    /// using fixed-size chunks for bit-identical thread invariance.
    pub fn analyze_suite_with_threads(
        values: &[f64],
        config: &BenfordConfig,
        num_threads: usize,
    ) -> Result<BenfordSuiteReport> {
        config.validate()?;
        if values.is_empty() {
            return Err(AmlgraphError::EmptyInput {
                context: "BenfordAnalyzer::analyze_suite".to_string(),
            });
        }

        let num_chunks = values.len().div_ceil(BENFORD_PARALLEL_CHUNK);
        let threads = if num_chunks <= 1 {
            1
        } else if num_threads == 0 {
            thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
                .min(num_chunks)
        } else {
            num_threads.max(1).min(num_chunks)
        };

        let mut partials = vec![BenfordChunkAccum::new(); num_chunks];
        if threads <= 1 {
            for (chunk, out) in values
                .chunks(BENFORD_PARALLEL_CHUNK)
                .zip(partials.iter_mut())
            {
                *out = accumulate_benford_chunk(chunk, config);
            }
        } else {
            let chunks_per_thread = num_chunks.div_ceil(threads);
            let elems_per_thread = chunks_per_thread * BENFORD_PARALLEL_CHUNK;
            thread::scope(|scope| {
                for (val_part, out_part) in values
                    .chunks(elems_per_thread)
                    .zip(partials.chunks_mut(chunks_per_thread))
                {
                    scope.spawn(move || {
                        for (chunk, out) in val_part
                            .chunks(BENFORD_PARALLEL_CHUNK)
                            .zip(out_part.iter_mut())
                        {
                            *out = accumulate_benford_chunk(chunk, config);
                        }
                    });
                }
            });
        }

        let mut combined = BenfordChunkAccum::new();
        for p in partials {
            combined.merge(p);
        }

        if combined.used_count == 0 {
            return Err(AmlgraphError::InsufficientSampleSize {
                required: 1,
                actual: 0,
                context: "BenfordAnalyzer::analyze_suite".to_string(),
            });
        }

        let n_u64 = combined.used_count as u64;
        let first_digit =
            build_test_result(BenfordTestKind::FirstDigit, &combined.counts_d1, n_u64)?;
        let second_digit =
            build_test_result(BenfordTestKind::SecondDigit, &combined.counts_d2, n_u64)?;
        let first_two_digits =
            build_test_result(BenfordTestKind::FirstTwoDigits, &combined.counts_d12, n_u64)?;

        let mantissa_arc = finalize_mantissa_arc(
            n_u64,
            combined.cos_acc.total(),
            combined.sin_acc.total(),
            &combined.mantissa_stats,
            combined.min_val,
            combined.max_val,
        );

        Ok(BenfordSuiteReport {
            total_input: values.len(),
            used_count: combined.used_count,
            excluded_non_finite: combined.excluded_non_finite,
            excluded_non_positive: combined.excluded_non_positive,
            excluded_below_min: combined.excluded_below_min,
            first_digit,
            second_digit,
            first_two_digits,
            mantissa_arc,
        })
    }

    /// Runs a single Benford digit test ($D_1$, $D_2$, or $D_{12}$).
    pub fn analyze_test(
        values: &[f64],
        kind: BenfordTestKind,
        config: &BenfordConfig,
    ) -> Result<BenfordTestResult> {
        config.validate()?;
        if values.is_empty() {
            return Err(AmlgraphError::EmptyInput {
                context: "BenfordAnalyzer::analyze_test".to_string(),
            });
        }

        let mut counts = vec![0_u64; kind.num_bins()];
        let mut used_count = 0_u64;

        for &raw in values {
            if let FilterOutcome::Valid(x) = filter_value(raw, config) {
                used_count += 1;
                let d12 = extract_first_two_digits(x);
                let bin = match kind {
                    BenfordTestKind::FirstDigit => usize::from(d12 / 10 - 1),
                    BenfordTestKind::SecondDigit => usize::from(d12 % 10),
                    BenfordTestKind::FirstTwoDigits => usize::from(d12 - 10),
                };
                counts[bin] += 1;
            }
        }

        if used_count == 0 {
            return Err(AmlgraphError::InsufficientSampleSize {
                required: 1,
                actual: 0,
                context: "BenfordAnalyzer::analyze_test".to_string(),
            });
        }

        build_test_result(kind, &counts, used_count)
    }

    /// Runs the Mantissa Arc Test (Alexander 2009; Nigrini 2012 Ch. 5).
    pub fn mantissa_arc_test(values: &[f64], config: &BenfordConfig) -> Result<MantissaArcResult> {
        config.validate()?;
        if values.is_empty() {
            return Err(AmlgraphError::EmptyInput {
                context: "BenfordAnalyzer::mantissa_arc_test".to_string(),
            });
        }

        let mut cos_acc = NeumaierSum::new();
        let mut sin_acc = NeumaierSum::new();
        let mut mantissa_stats = WelfordStats::new();
        let mut min_val = f64::INFINITY;
        let mut max_val = 0.0_f64;
        let mut used_count = 0_u64;

        for &raw in values {
            if let FilterOutcome::Valid(x) = filter_value(raw, config) {
                used_count += 1;
                let m = extract_mantissa_from_log10(x.log10());
                let (sin_v, cos_v) = (std::f64::consts::TAU * m).sin_cos();
                cos_acc.add(cos_v);
                sin_acc.add(sin_v);
                mantissa_stats.push_finite(m);
                if x < min_val {
                    min_val = x;
                }
                if x > max_val {
                    max_val = x;
                }
            }
        }

        if used_count == 0 {
            return Err(AmlgraphError::InsufficientSampleSize {
                required: 1,
                actual: 0,
                context: "BenfordAnalyzer::mantissa_arc_test".to_string(),
            });
        }

        Ok(finalize_mantissa_arc(
            used_count,
            cos_acc.total(),
            sin_acc.total(),
            &mantissa_stats,
            min_val,
            max_val,
        ))
    }
}

enum FilterOutcome {
    Valid(f64),
    NonFinite,
    NonPositive,
    BelowMin,
}

#[inline]
fn filter_value(raw: f64, config: &BenfordConfig) -> FilterOutcome {
    if !raw.is_finite() {
        return FilterOutcome::NonFinite;
    }
    let x = if config.use_absolute_value {
        raw.abs()
    } else {
        raw
    };
    if x <= 0.0 {
        return FilterOutcome::NonPositive;
    }
    if let Some(min_v) = config.min_value {
        if x < min_v {
            return FilterOutcome::BelowMin;
        }
    }
    FilterOutcome::Valid(x)
}

/// Zero-allocation stack buffer for exact 12-significant-digit IEEE-754 scientific formatting.
struct StackBuf {
    buf: [u8; 48],
    len: usize,
}

impl StackBuf {
    #[inline]
    fn new() -> Self {
        Self {
            buf: [0; 48],
            len: 0,
        }
    }
}

impl fmt::Write for StackBuf {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        if self.len + bytes.len() > self.buf.len() {
            return Err(fmt::Error);
        }
        self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
        Ok(())
    }
}

#[derive(Clone)]
struct BenfordChunkAccum {
    counts_d1: [u64; 9],
    counts_d2: [u64; 10],
    counts_d12: [u64; 90],
    cos_acc: NeumaierSum,
    sin_acc: NeumaierSum,
    mantissa_stats: WelfordStats,
    min_val: f64,
    max_val: f64,
    excluded_non_finite: usize,
    excluded_non_positive: usize,
    excluded_below_min: usize,
    used_count: usize,
}

impl BenfordChunkAccum {
    fn new() -> Self {
        Self {
            counts_d1: [0_u64; 9],
            counts_d2: [0_u64; 10],
            counts_d12: [0_u64; 90],
            cos_acc: NeumaierSum::new(),
            sin_acc: NeumaierSum::new(),
            mantissa_stats: WelfordStats::new(),
            min_val: f64::INFINITY,
            max_val: 0.0_f64,
            excluded_non_finite: 0,
            excluded_non_positive: 0,
            excluded_below_min: 0,
            used_count: 0,
        }
    }

    fn merge(&mut self, other: Self) {
        for i in 0..9 {
            self.counts_d1[i] += other.counts_d1[i];
        }
        for i in 0..10 {
            self.counts_d2[i] += other.counts_d2[i];
        }
        for i in 0..90 {
            self.counts_d12[i] += other.counts_d12[i];
        }
        self.cos_acc.merge(other.cos_acc);
        self.sin_acc.merge(other.sin_acc);
        self.mantissa_stats.merge(other.mantissa_stats);
        if other.min_val < self.min_val {
            self.min_val = other.min_val;
        }
        if other.max_val > self.max_val {
            self.max_val = other.max_val;
        }
        self.excluded_non_finite += other.excluded_non_finite;
        self.excluded_non_positive += other.excluded_non_positive;
        self.excluded_below_min += other.excluded_below_min;
        self.used_count += other.used_count;
    }
}

fn accumulate_benford_chunk(values: &[f64], config: &BenfordConfig) -> BenfordChunkAccum {
    let mut acc = BenfordChunkAccum::new();
    for &raw in values {
        match filter_value(raw, config) {
            FilterOutcome::Valid(x) => {
                acc.used_count += 1;
                let l10 = x.log10();
                let exp_f = l10.floor();
                let d12 = extract_first_two_digits_with_log10_floor(x, exp_f);
                let d1 = d12 / 10;
                let d2 = d12 % 10;
                acc.counts_d1[usize::from(d1 - 1)] += 1;
                acc.counts_d2[usize::from(d2)] += 1;
                acc.counts_d12[usize::from(d12 - 10)] += 1;

                let m = extract_mantissa_with_floor(l10, exp_f);
                let (sin_v, cos_v) = (std::f64::consts::TAU * m).sin_cos();
                acc.cos_acc.add(cos_v);
                acc.sin_acc.add(sin_v);
                acc.mantissa_stats.push_finite(m);
                if x < acc.min_val {
                    acc.min_val = x;
                }
                if x > acc.max_val {
                    acc.max_val = x;
                }
            }
            FilterOutcome::NonFinite => acc.excluded_non_finite += 1,
            FilterOutcome::NonPositive => acc.excluded_non_positive += 1,
            FilterOutcome::BelowMin => acc.excluded_below_min += 1,
        }
    }
    acc
}

/// Zero-allocation stack computation of $D_1$ MAD for edge slices (ignoring any non-positive/non-finite weights).
#[inline]
pub(crate) fn first_digit_mad_from_edge_slices(
    out_eids: &[usize],
    in_eids: &[usize],
    all_amounts: &[f64],
) -> f64 {
    let mut counts = [0_u64; 9];
    let mut used = 0_usize;
    for &eid in out_eids.iter().chain(in_eids.iter()) {
        let amt = all_amounts[eid];
        if amt.is_finite() && amt > 0.0 {
            let d12 = extract_first_two_digits(amt);
            counts[usize::from(d12 / 10 - 1)] += 1;
            used += 1;
        }
    }
    if used == 0 {
        return 0.0;
    }
    let inv_n = 1.0 / (used as f64);
    let mut mad_acc = NeumaierSum::new();
    for (idx, &obs) in counts.iter().enumerate() {
        let obs_prop = (obs as f64) * inv_n;
        mad_acc.add((obs_prop - EXPECTED_D1_PROBS[idx]).abs());
    }
    mad_acc.total() / 9.0
}

/// Extracts exact first two significant decimal digits $D_{12} \in \{10, \dots, 99\}$
/// for any strictly positive finite `f64`, immune to binary floating-point boundary artifacts.
#[inline]
pub(crate) fn extract_first_two_digits(x: f64) -> u8 {
    extract_first_two_digits_with_log10_floor(x, x.log10().floor())
}

#[inline]
fn extract_first_two_digits_with_log10_floor(x: f64, exp_f: f64) -> u8 {
    // Fast path for normal values safely away from integer digit boundaries.
    if (1.0e-290..1.0e290).contains(&x) {
        let exp = exp_f as i32;
        let abs_exp = exp.unsigned_abs() as usize;
        let scaled = if abs_exp < EXACT_POW10.len() {
            if exp >= 0 {
                x / EXACT_POW10[abs_exp]
            } else {
                x * EXACT_POW10[abs_exp]
            }
        } else if exp >= 0 {
            x / 10.0_f64.powi(exp)
        } else {
            x * 10.0_f64.powi(-exp)
        };
        let s10 = scaled * 10.0;
        if (10.000_000_01..99.999_999_99).contains(&s10) {
            let floored = s10.floor();
            let frac = s10 - floored;
            if frac > 1.0e-8 && frac < 1.0 - 1.0e-8 {
                return floored as u8;
            }
        }
    }

    // Exact decimal fallback: 12 significant digits in scientific notation ("D.DDDDDDDDDDDe...").
    let mut sb = StackBuf::new();
    let _ = write!(&mut sb, "{x:.11e}");
    let d1 = sb.buf[0].saturating_sub(b'0').clamp(1, 9);
    let d2 = if sb.len > 2 && sb.buf[1] == b'.' {
        sb.buf[2].saturating_sub(b'0').min(9)
    } else {
        0
    };
    d1 * 10 + d2
}

/// Extracts base-10 mantissa $m(x) = \log_{10}(x) - \lfloor \log_{10}(x) \rfloor \in [0, 1)$,
/// snapping exact decimal powers of 10 cleanly to `0.0`.
#[inline]
fn extract_mantissa_from_log10(l10: f64) -> f64 {
    extract_mantissa_with_floor(l10, l10.floor())
}

#[inline]
fn extract_mantissa_with_floor(l10: f64, exp_f: f64) -> f64 {
    let m = l10 - exp_f;
    if !(1.0e-14..=(1.0 - 1.0e-14)).contains(&m) {
        0.0
    } else {
        m
    }
}

fn build_test_result(
    kind: BenfordTestKind,
    counts: &[u64],
    n_valid: u64,
) -> Result<BenfordTestResult> {
    let k_bins = kind.num_bins();
    let df = kind.degrees_of_freedom();
    let nf = n_valid as f64;
    let continuity = 0.5 / nf;

    let mut chi2_acc = NeumaierSum::new();
    let mut g_acc = NeumaierSum::new();
    let mut mad_acc = NeumaierSum::new();
    let mut digits = Vec::with_capacity(k_bins);

    for (idx, &obs) in counts.iter().enumerate() {
        let digit = match kind {
            BenfordTestKind::FirstDigit => (idx + 1) as u8,
            BenfordTestKind::SecondDigit => idx as u8,
            BenfordTestKind::FirstTwoDigits => (idx + 10) as u8,
        };
        let expected_prop = BenfordAnalyzer::expected_prob(kind, digit)?;
        let expected_count = nf * expected_prop;
        let obs_f = obs as f64;
        let observed_prop = obs_f / nf;
        let deviation = observed_prop - expected_prop;

        let diff = obs_f - expected_count;
        chi2_acc.add((diff * diff) / expected_count);
        if obs > 0 {
            g_acc.add(obs_f * (obs_f / expected_count).ln());
        }
        mad_acc.add(deviation.abs());

        let abs_dev = deviation.abs();
        let z_statistic = if abs_dev > continuity {
            let se = (expected_prop * (1.0 - expected_prop) / nf).sqrt();
            (abs_dev - continuity) / se
        } else {
            0.0
        };
        let z_pvalue = normal_two_sided_pvalue(z_statistic)?;

        digits.push(DigitStat {
            digit,
            observed_count: obs,
            expected_count,
            observed_prop,
            expected_prop,
            deviation,
            z_statistic,
            z_pvalue,
        });
    }

    let chi2_stat = chi2_acc.total().max(0.0);
    let chi2_pvalue = chi2_survival_pvalue(chi2_stat, df)?;
    let g_stat = (2.0 * g_acc.total()).max(0.0);
    let g_pvalue = chi2_survival_pvalue(g_stat, df)?;
    let mad = mad_acc.total() / (k_bins as f64);
    let conformity = ConformityLevel::classify_mad(kind, mad);

    Ok(BenfordTestResult {
        kind,
        n_valid,
        degrees_of_freedom: df,
        chi2_stat,
        chi2_pvalue,
        g_stat,
        g_pvalue,
        mad,
        conformity,
        digits,
    })
}

fn finalize_mantissa_arc(
    n_valid: u64,
    cos_sum: f64,
    sin_sum: f64,
    mantissa_stats: &WelfordStats,
    min_val: f64,
    max_val: f64,
) -> MantissaArcResult {
    let nf = n_valid as f64;
    let mean_cos = cos_sum / nf;
    let mean_sin = sin_sum / nf;
    let l2_stat = mean_cos * mean_cos + mean_sin * mean_sin;
    let rayleigh_pvalue = (-nf * l2_stat).exp().clamp(0.0, 1.0);
    let mean_mantissa = mantissa_stats.mean().unwrap_or(0.0);
    let variance_mantissa = mantissa_stats.variance_sample().unwrap_or(0.0);
    let order_of_magnitude = if min_val > 0.0 && max_val >= min_val {
        (max_val.log10() - min_val.log10()).max(0.0)
    } else {
        0.0
    };

    MantissaArcResult {
        n_valid,
        mean_cos,
        mean_sin,
        l2_stat,
        rayleigh_pvalue,
        mean_mantissa,
        variance_mantissa,
        order_of_magnitude,
    }
}
