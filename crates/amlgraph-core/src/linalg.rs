//! Numerically stable linear algebra, compensated summation, online moments,
//! and special functions in pure IEEE-754 `f64` Rust.
//!
//! Reference: `docs/MATH_SPEC.md`, Section 8.

use crate::error::{AmlgraphError, Result};

/// Euler-Mascheroni constant $\gamma \approx 0.57721566490153286061$.
pub const EULER_MASCHERONI: f64 = std::f64::consts::EULER_GAMMA;

/// Natural logarithm of $\sqrt{2\pi}$.
const HALF_LN_TWO_PI: f64 = 0.918_938_533_204_672_7;

/// Godfrey (2001) Lanczos coefficients ($g = 7, N = 9$) for $\ln \Gamma(z)$.
const LANCZOS_G: f64 = 7.0;
const LANCZOS_COEFFS: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

/// Classic Kahan compensated summation accumulator.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct KahanSum {
    sum: f64,
    compensation: f64,
}

impl KahanSum {
    /// Creates a zero-initialized accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            compensation: 0.0,
        }
    }

    /// Adds a single value `x` with low-order bit compensation.
    #[inline]
    pub fn add(&mut self, x: f64) {
        let y = x - self.compensation;
        let t = self.sum + y;
        self.compensation = (t - self.sum) - y;
        self.sum = t;
    }

    /// Returns the compensated total.
    #[inline]
    pub const fn total(&self) -> f64 {
        self.sum
    }
}

/// Neumaier (1974) improved Kahan-Babuška compensated summation accumulator.
///
/// Handles arbitrary magnitude ordering (including cases where $|x| > |\text{sum}|$).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NeumaierSum {
    sum: f64,
    compensation: f64,
}

impl NeumaierSum {
    /// Creates a zero-initialized accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            compensation: 0.0,
        }
    }

    /// Adds a single value `x` using Neumaier's symmetric branch compensation.
    #[inline]
    pub fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.compensation += (self.sum - t) + x;
        } else {
            self.compensation += (x - t) + self.sum;
        }
        self.sum = t;
    }

    /// Combines another [`NeumaierSum`] into `self`.
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.add(other.sum);
        self.add(other.compensation);
    }

    /// Returns the final compensated total `sum + compensation`.
    #[inline]
    pub fn total(&self) -> f64 {
        self.sum + self.compensation
    }

    /// Returns raw `(sum, compensation)` parts for lock-free atomic reduction buffers.
    #[inline]
    pub(crate) const fn parts(&self) -> (f64, f64) {
        (self.sum, self.compensation)
    }

    /// Reconstructs an accumulator from raw `(sum, compensation)` parts.
    #[inline]
    pub(crate) const fn from_parts(sum: f64, compensation: f64) -> Self {
        Self { sum, compensation }
    }
}

/// Welford (1962) single-pass numerically stable online mean, variance, min, and max tracker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WelfordStats {
    count: u64,
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
}

impl Default for WelfordStats {
    fn default() -> Self {
        Self::new()
    }
}

impl WelfordStats {
    /// Creates an empty statistics accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    /// Incorporates a finite observation `x`.
    pub fn push(&mut self, x: f64) -> Result<()> {
        if !x.is_finite() {
            return Err(AmlgraphError::non_finite("WelfordStats::push"));
        }
        self.push_finite(x);
        Ok(())
    }

    /// Fast path incorporating an observation already verified to be finite.
    #[inline]
    pub(crate) fn push_finite(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
        if x < self.min {
            self.min = x;
        }
        if x > self.max {
            self.max = x;
        }
    }

    /// Merges another [`WelfordStats`] accumulator into `self` using the exact
    /// parallel update formula of Chan, Golub & LeVeque (1979).
    #[inline]
    pub fn merge(&mut self, other: Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = other;
            return;
        }
        let n_a = self.count as f64;
        let n_b = other.count as f64;
        let n = n_a + n_b;
        let delta = other.mean - self.mean;
        self.mean += delta * (n_b / n);
        self.m2 += other.m2 + (delta * delta) * (n_a * n_b / n);
        self.count += other.count;
        if other.min < self.min {
            self.min = other.min;
        }
        if other.max > self.max {
            self.max = other.max;
        }
    }

    /// Returns the number of ingested observations.
    #[inline]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Returns the sample mean, or `None` if no observations have been pushed.
    #[inline]
    pub fn mean(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean)
        }
    }

    /// Returns the unbiased sample variance ($M_2 / (n - 1)$), or `None` if $n < 2$.
    #[inline]
    pub fn variance_sample(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some((self.m2 / ((self.count - 1) as f64)).max(0.0))
        }
    }

    /// Returns the population variance ($M_2 / n$), or `None` if $n < 1$.
    #[inline]
    pub fn variance_population(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some((self.m2 / (self.count as f64)).max(0.0))
        }
    }

    /// Returns the unbiased sample standard deviation, or `None` if $n < 2$.
    #[inline]
    pub fn std_sample(&self) -> Option<f64> {
        self.variance_sample().map(f64::sqrt)
    }

    /// Returns the population standard deviation, or `None` if $n < 1$.
    #[inline]
    pub fn std_population(&self) -> Option<f64> {
        self.variance_population().map(f64::sqrt)
    }

    /// Returns the observed minimum, or `None` if empty.
    #[inline]
    pub fn min(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.min)
        }
    }

    /// Returns the observed maximum, or `None` if empty.
    #[inline]
    pub fn max(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.max)
        }
    }
}

/// Computes $\ln\!\left(\sum_i \exp(z_i)\right)$ without overflow or underflow.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(AmlgraphError::EmptyInput {
            context: "log_sum_exp".to_string(),
        });
    }
    let mut max_val = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() {
            return Err(AmlgraphError::non_finite("log_sum_exp"));
        }
        if v > max_val {
            max_val = v;
        }
    }
    if max_val == f64::NEG_INFINITY {
        return Ok(f64::NEG_INFINITY);
    }
    if max_val == f64::INFINITY {
        return Ok(f64::INFINITY);
    }
    let mut acc = NeumaierSum::new();
    for &v in values {
        acc.add((v - max_val).exp());
    }
    Ok(max_val + acc.total().ln())
}

/// Computes the 4-way unrolled Neumaier-compensated $L_1$ norm $\sum_i |x_i|$.
pub fn l1_norm(values: &[f64]) -> f64 {
    let mut acc0 = NeumaierSum::new();
    let mut acc1 = NeumaierSum::new();
    let mut acc2 = NeumaierSum::new();
    let mut acc3 = NeumaierSum::new();

    let (chunks, rem) = values.as_chunks::<4>();
    for c in chunks {
        acc0.add(c[0].abs());
        acc1.add(c[1].abs());
        acc2.add(c[2].abs());
        acc3.add(c[3].abs());
    }
    for &v in rem {
        acc0.add(v.abs());
    }
    acc0.merge(acc1);
    acc2.merge(acc3);
    acc0.merge(acc2);
    acc0.total()
}

/// Computes the 4-way unrolled Neumaier-compensated $L_1$ distance $\sum_i |a_i - b_i|$.
///
/// Rejects `NaN` inputs or indeterminate `inf - inf` differences with [`AmlgraphError::NonFiniteValue`].
pub fn l1_distance(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(AmlgraphError::DimensionMismatch {
            expected: a.len(),
            actual: b.len(),
            context: "l1_distance".to_string(),
        });
    }
    let mut acc0 = NeumaierSum::new();
    let mut acc1 = NeumaierSum::new();
    let mut acc2 = NeumaierSum::new();
    let mut acc3 = NeumaierSum::new();

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();

    for (ca, cb) in a_chunks.iter().zip(b_chunks.iter()) {
        let d0 = (ca[0] - cb[0]).abs();
        let d1 = (ca[1] - cb[1]).abs();
        let d2 = (ca[2] - cb[2]).abs();
        let d3 = (ca[3] - cb[3]).abs();
        if d0.is_nan() || d1.is_nan() || d2.is_nan() || d3.is_nan() {
            return Err(AmlgraphError::non_finite("l1_distance"));
        }
        acc0.add(d0);
        acc1.add(d1);
        acc2.add(d2);
        acc3.add(d3);
    }
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        let d = (x - y).abs();
        if d.is_nan() {
            return Err(AmlgraphError::non_finite("l1_distance"));
        }
        acc0.add(d);
    }
    acc0.merge(acc1);
    acc2.merge(acc3);
    acc0.merge(acc2);
    let total = acc0.total();
    if total.is_nan() {
        return Err(AmlgraphError::non_finite("l1_distance"));
    }
    Ok(total)
}

/// Computes the 4-way unrolled $L_\infty$ distance $\max_i |a_i - b_i|$.
///
/// Rejects `NaN` inputs or indeterminate `inf - inf` differences with [`AmlgraphError::NonFiniteValue`].
pub fn linf_distance(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(AmlgraphError::DimensionMismatch {
            expected: a.len(),
            actual: b.len(),
            context: "linf_distance".to_string(),
        });
    }
    let mut m0 = 0.0_f64;
    let mut m1 = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut m3 = 0.0_f64;

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();

    for (ca, cb) in a_chunks.iter().zip(b_chunks.iter()) {
        let d0 = (ca[0] - cb[0]).abs();
        let d1 = (ca[1] - cb[1]).abs();
        let d2 = (ca[2] - cb[2]).abs();
        let d3 = (ca[3] - cb[3]).abs();
        if d0.is_nan() || d1.is_nan() || d2.is_nan() || d3.is_nan() {
            return Err(AmlgraphError::non_finite("linf_distance"));
        }
        if d0 > m0 {
            m0 = d0;
        }
        if d1 > m1 {
            m1 = d1;
        }
        if d2 > m2 {
            m2 = d2;
        }
        if d3 > m3 {
            m3 = d3;
        }
    }
    let mut max_diff = m0.max(m1).max(m2.max(m3));
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        let d = (x - y).abs();
        if d.is_nan() {
            return Err(AmlgraphError::non_finite("linf_distance"));
        }
        if d > max_diff {
            max_diff = d;
        }
    }
    Ok(max_diff)
}

/// Computes the scaled Euclidean ($L_2$) norm $\sqrt{\sum_i x_i^2}$ without overflow using 4x unrolling.
///
/// Properly propagates `NaN` (if any element is `NaN`) and `+inf` (if any element is infinite).
pub fn l2_norm(values: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut has_nan = false;

    let (chunks, rem) = values.as_chunks::<4>();
    for c in chunks {
        let a0 = c[0].abs();
        let a1 = c[1].abs();
        let a2 = c[2].abs();
        let a3 = c[3].abs();
        if a0.is_nan() || a1.is_nan() || a2.is_nan() || a3.is_nan() {
            has_nan = true;
        }
        if a0 > s0 {
            s0 = a0;
        }
        if a1 > s1 {
            s1 = a1;
        }
        if a2 > s2 {
            s2 = a2;
        }
        if a3 > s3 {
            s3 = a3;
        }
    }
    let mut scale = s0.max(s1).max(s2.max(s3));
    for &v in rem {
        let av = v.abs();
        if av.is_nan() {
            has_nan = true;
        } else if av > scale {
            scale = av;
        }
    }
    if has_nan {
        return f64::NAN;
    }
    if scale.is_infinite() {
        return f64::INFINITY;
    }
    if scale == 0.0 {
        return 0.0;
    }
    let inv_scale = 1.0 / scale;
    let mut acc0 = NeumaierSum::new();
    let mut acc1 = NeumaierSum::new();
    let mut acc2 = NeumaierSum::new();
    let mut acc3 = NeumaierSum::new();

    let (chunks2, rem2) = values.as_chunks::<4>();
    if inv_scale.is_finite() {
        for c in chunks2 {
            let r0 = c[0] * inv_scale;
            let r1 = c[1] * inv_scale;
            let r2 = c[2] * inv_scale;
            let r3 = c[3] * inv_scale;
            acc0.add(r0 * r0);
            acc1.add(r1 * r1);
            acc2.add(r2 * r2);
            acc3.add(r3 * r3);
        }
        for &v in rem2 {
            let r = v * inv_scale;
            acc0.add(r * r);
        }
    } else {
        // Subnormal `scale`: `1.0 / scale` overflows to +inf, whereas `v / scale` stays in [-1, 1].
        for c in chunks2 {
            let r0 = c[0] / scale;
            let r1 = c[1] / scale;
            let r2 = c[2] / scale;
            let r3 = c[3] / scale;
            acc0.add(r0 * r0);
            acc1.add(r1 * r1);
            acc2.add(r2 * r2);
            acc3.add(r3 * r3);
        }
        for &v in rem2 {
            let r = v / scale;
            acc0.add(r * r);
        }
    }
    acc0.merge(acc1);
    acc2.merge(acc3);
    acc0.merge(acc2);
    scale * acc0.total().sqrt()
}

/// Computes the 4-way unrolled Neumaier-compensated inner product $\sum_i a_i b_i$.
pub fn dot_neumaier(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(AmlgraphError::DimensionMismatch {
            expected: a.len(),
            actual: b.len(),
            context: "dot_neumaier".to_string(),
        });
    }
    Ok(dot_neumaier_unchecked(a, b))
}

/// Internal 4-way unrolled Neumaier inner product for equal-length slices.
#[inline]
pub(crate) fn dot_neumaier_unchecked(a: &[f64], b: &[f64]) -> f64 {
    let mut acc0 = NeumaierSum::new();
    let mut acc1 = NeumaierSum::new();
    let mut acc2 = NeumaierSum::new();
    let mut acc3 = NeumaierSum::new();

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();

    for (ca, cb) in a_chunks.iter().zip(b_chunks.iter()) {
        acc0.add(ca[0] * cb[0]);
        acc1.add(ca[1] * cb[1]);
        acc2.add(ca[2] * cb[2]);
        acc3.add(ca[3] * cb[3]);
    }
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        acc0.add(x * y);
    }
    acc0.merge(acc1);
    acc2.merge(acc3);
    acc0.merge(acc2);
    acc0.total()
}

/// Computes $\ln \Gamma(z)$ for real $z > 0$ using the Lanczos ($g = 7, N = 9$) approximation.
///
/// Relative accuracy is better than $2 \times 10^{-15}$ across positive IEEE-754 inputs.
pub fn ln_gamma(z: f64) -> Result<f64> {
    if !z.is_finite() || z <= 0.0 {
        return Err(AmlgraphError::invalid_param(
            "z",
            "ln_gamma requires a finite strictly positive argument",
        ));
    }
    if z < 0.5 {
        let sin_pi_z = (std::f64::consts::PI * z).sin();
        if sin_pi_z <= 0.0 {
            return Err(AmlgraphError::invalid_param(
                "z",
                "reflection pole encountered in ln_gamma",
            ));
        }
        let reflected = ln_gamma(1.0 - z)?;
        return Ok(std::f64::consts::PI.ln() - sin_pi_z.ln() - reflected);
    }
    let zm1 = z - 1.0;
    let mut x = LANCZOS_COEFFS[0];
    for (idx, &coeff) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        x += coeff / (zm1 + (idx as f64));
    }
    let t = zm1 + LANCZOS_G + 0.5;
    Ok(HALF_LN_TWO_PI + (zm1 + 0.5) * t.ln() - t + x.ln())
}

/// Computes the regularized lower incomplete gamma function $P(a, x) = \gamma(a, x) / \Gamma(a)$.
pub fn regularized_gamma_p(a: f64, x: f64) -> Result<f64> {
    validate_gamma_args(a, x)?;
    if x == 0.0 {
        return Ok(0.0);
    }
    if x < a + 1.0 {
        gamma_series_p(a, x)
    } else {
        let q = gamma_cf_q(a, x)?;
        Ok((1.0 - q).clamp(0.0, 1.0))
    }
}

/// Computes the regularized upper incomplete gamma function $Q(a, x) = \Gamma(a, x) / \Gamma(a) = 1 - P(a, x)$.
pub fn regularized_gamma_q(a: f64, x: f64) -> Result<f64> {
    validate_gamma_args(a, x)?;
    if x == 0.0 {
        return Ok(1.0);
    }
    if x < a + 1.0 {
        let p = gamma_series_p(a, x)?;
        Ok((1.0 - p).clamp(0.0, 1.0))
    } else {
        gamma_cf_q(a, x)
    }
}

fn validate_gamma_args(a: f64, x: f64) -> Result<()> {
    if !a.is_finite() || a <= 0.0 {
        return Err(AmlgraphError::invalid_param(
            "a",
            "incomplete gamma shape `a` must be finite and strictly positive",
        ));
    }
    if !x.is_finite() || x < 0.0 {
        return Err(AmlgraphError::invalid_param(
            "x",
            "incomplete gamma argument `x` must be finite and non-negative",
        ));
    }
    Ok(())
}

/// Power series evaluation of $P(a, x)$ for $0 < x < a + 1$.
fn gamma_series_p(a: f64, x: f64) -> Result<f64> {
    const MAX_ITER: usize = 10_000;
    const EPS: f64 = 1.0e-15;

    let lg = ln_gamma(a)?;
    let mut ap = a;
    let mut term = 1.0 / a;
    let mut sum = term;

    for _ in 0..MAX_ITER {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if term.abs() <= sum.abs() * EPS {
            let log_prefactor = -x + a * x.ln() - lg;
            let val = sum * log_prefactor.exp();
            return Ok(val.clamp(0.0, 1.0));
        }
    }

    Err(AmlgraphError::ConvergenceFailure {
        algorithm: "gamma_series_p".to_string(),
        iterations: MAX_ITER,
        residual: term.abs(),
    })
}

/// Modified Lentz (1976) continued-fraction evaluation of $Q(a, x)$ for $x \ge a + 1$.
fn gamma_cf_q(a: f64, x: f64) -> Result<f64> {
    const MAX_ITER: usize = 10_000;
    const EPS: f64 = 1.0e-15;
    const FPMIN: f64 = 1.0e-30;

    let lg = ln_gamma(a)?;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = if b.abs() < FPMIN {
        1.0 / FPMIN
    } else {
        1.0 / b
    };
    let mut h = d;
    let mut delta = 0.0_f64;

    for i in 1..=MAX_ITER {
        let fi = i as f64;
        let an = -fi * (fi - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() <= EPS {
            let log_prefactor = -x + a * x.ln() - lg;
            let prefactor = log_prefactor.exp();
            if prefactor == 0.0 {
                return Ok(0.0);
            }
            return Ok((prefactor * h).clamp(0.0, 1.0));
        }
    }

    Err(AmlgraphError::ConvergenceFailure {
        algorithm: "gamma_cf_q".to_string(),
        iterations: MAX_ITER,
        residual: (delta - 1.0).abs(),
    })
}

/// Computes the exact upper-tail p-value $P(\chi^2_{\mathrm{df}} \ge \text{stat}) = Q(\mathrm{df}/2, \text{stat}/2)$.
pub fn chi2_survival_pvalue(chi2_stat: f64, df: usize) -> Result<f64> {
    if df == 0 {
        return Err(AmlgraphError::invalid_param(
            "df",
            "chi-square degrees of freedom must be >= 1",
        ));
    }
    if !chi2_stat.is_finite() || chi2_stat < 0.0 {
        return Err(AmlgraphError::invalid_param(
            "chi2_stat",
            "chi-square statistic must be finite and non-negative",
        ));
    }
    regularized_gamma_q(0.5 * (df as f64), 0.5 * chi2_stat)
}

/// Computes the complementary error function $\mathrm{erfc}(x)$ to $< 10^{-14}$ precision.
pub fn erfc(x: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(AmlgraphError::non_finite("erfc"));
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    let ax = x.abs();
    let q = if ax > 27.5 {
        0.0
    } else {
        regularized_gamma_q(0.5, ax * ax)?
    };
    if x > 0.0 {
        Ok(q)
    } else {
        Ok((2.0 - q).clamp(0.0, 2.0))
    }
}

/// Computes the exact two-sided standard normal p-value $2(1 - \Phi(|z|)) = \mathrm{erfc}(|z| / \sqrt{2})$.
pub fn normal_two_sided_pvalue(z: f64) -> Result<f64> {
    if !z.is_finite() {
        return Err(AmlgraphError::non_finite("normal_two_sided_pvalue"));
    }
    erfc(z.abs() / std::f64::consts::SQRT_2)
}

/// Computes the error function $\mathrm{erf}(x) = 1 - \mathrm{erfc}(x)$ to $< 10^{-14}$ precision.
pub fn erf(x: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(AmlgraphError::non_finite("erf"));
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    let ax = x.abs();
    let p = if ax > 27.5 {
        1.0
    } else {
        regularized_gamma_p(0.5, ax * ax)?
    };
    if x > 0.0 {
        Ok(p)
    } else {
        Ok(-p)
    }
}

/// Computes the standard normal CDF $\Phi(z) = \frac{1}{2}\mathrm{erfc}(-z / \sqrt{2})$.
pub fn normal_cdf(z: f64) -> Result<f64> {
    if !z.is_finite() {
        return Err(AmlgraphError::non_finite("normal_cdf"));
    }
    let val = 0.5 * erfc(-z / std::f64::consts::SQRT_2)?;
    Ok(val.clamp(0.0, 1.0))
}

/// Computes the standard normal quantile $\Phi^{-1}(p)$ for $p \in (0, 1)$ to $< 10^{-14}$ accuracy
/// using Acklam's rational approximation followed by one Halley refinement step.
pub fn normal_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(AmlgraphError::invalid_param(
            "p",
            "normal_inv_cdf requires p strictly in (0, 1)",
        ));
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_69e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // One Halley refinement step for full IEEE-754 f64 accuracy.
    // Evaluate upper-tail directly for p > 0.5 to avoid 1 - Q cancellation near p -> 1.
    let err = if p <= 0.5 {
        0.5 * erfc(-x / std::f64::consts::SQRT_2)? - p
    } else {
        (1.0 - p) - 0.5 * erfc(x / std::f64::consts::SQRT_2)?
    };
    let pdf = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    if pdf > 0.0 {
        let u = err / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }
    Ok(x)
}

/// Computes the chi-square cumulative distribution function $P(\chi^2_{\mathrm{df}} \le x)$.
pub fn chi2_cdf(x: f64, df: usize) -> Result<f64> {
    if df == 0 {
        return Err(AmlgraphError::invalid_param(
            "df",
            "chi-square degrees of freedom must be >= 1",
        ));
    }
    if !x.is_finite() || x < 0.0 {
        return Err(AmlgraphError::invalid_param(
            "x",
            "chi-square quantile must be finite and non-negative",
        ));
    }
    regularized_gamma_p(0.5 * (df as f64), 0.5 * x)
}

/// Computes the chi-square quantile $F^{-1}_{\chi^2_{\mathrm{df}}}(p)$ for $p \in (0, 1)$
/// via Wilson-Hilferty initialization and safeguarded Newton-Raphson to $< 10^{-12}$ accuracy.
pub fn chi2_inv_cdf(p: f64, df: usize) -> Result<f64> {
    if df == 0 {
        return Err(AmlgraphError::invalid_param(
            "df",
            "chi-square degrees of freedom must be >= 1",
        ));
    }
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(AmlgraphError::invalid_param(
            "p",
            "chi2_inv_cdf requires p strictly in (0, 1)",
        ));
    }
    let k = df as f64;
    let a = 0.5 * k;
    let lg_a = ln_gamma(a)?;
    let z = normal_inv_cdf(p)?;
    let wh_term = 1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)).sqrt();
    let mut x = if wh_term > 0.0 {
        k * wh_term * wh_term * wh_term
    } else {
        // Exact leading-order small-x asymptotic: P(a, x/2) ~ (x/2)^a / Gamma(a + 1).
        let lg_a1 = ln_gamma(a + 1.0)?;
        let log_half_x = (p.ln() + lg_a1) / a;
        2.0 * log_half_x.exp()
    };
    if !x.is_finite() || x <= 0.0 {
        x = f64::MIN_POSITIVE;
    }

    let mut lo = 0.0_f64;
    let mut hi = f64::INFINITY;
    let q_tail = 1.0 - p;
    let tail_scale = p.min(q_tail);
    let mut last_diff = f64::INFINITY;

    for _ in 0..120 {
        // Evaluate via upper-tail Q(a, x/2) when p > 0.5 to avoid 1 - Q cancellation near p -> 1.
        let diff = if p <= 0.5 {
            regularized_gamma_p(a, 0.5 * x)? - p
        } else {
            q_tail - regularized_gamma_q(a, 0.5 * x)?
        };
        last_diff = diff.abs();
        if last_diff <= 1.0e-13 * tail_scale.max(1.0e-300) {
            return Ok(x);
        }
        if diff < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        let log_pdf = (a - 1.0) * (0.5 * x).ln() - 0.5 * x - lg_a - std::f64::consts::LN_2;
        let pdf = log_pdf.exp();
        let next = if pdf > 0.0 && pdf.is_finite() {
            let cand = x - diff / pdf;
            if cand > lo && cand < hi {
                cand
            } else if hi.is_finite() {
                0.5 * (lo + hi)
            } else {
                x * 2.0
            }
        } else if hi.is_finite() {
            0.5 * (lo + hi)
        } else {
            x * 2.0
        };
        if (next - x).abs() <= 1.0e-13 * next.abs().max(x.abs()) {
            return Ok(next);
        }
        x = next;
    }
    if hi.is_finite() && (hi - lo) <= 1.0e-11 * x.abs() {
        return Ok(x);
    }
    Err(AmlgraphError::ConvergenceFailure {
        algorithm: "chi2_inv_cdf".to_string(),
        iterations: 120,
        residual: last_diff,
    })
}

/// Solves the dense linear system $\mathbf{A}\mathbf{x} = \mathbf{b}$ ($n \times n$, row-major)
/// using Gaussian elimination with partial pivoting and Neumaier-compensated back-substitution.
pub fn lu_solve(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>> {
    if n == 0 {
        return Err(AmlgraphError::EmptyInput {
            context: "lu_solve".to_string(),
        });
    }
    let expected = n
        .checked_mul(n)
        .ok_or_else(|| AmlgraphError::invalid_param("n", "matrix dimension overflow"))?;
    if a.len() != expected {
        return Err(AmlgraphError::DimensionMismatch {
            expected,
            actual: a.len(),
            context: "lu_solve matrix A".to_string(),
        });
    }
    if b.len() != n {
        return Err(AmlgraphError::DimensionMismatch {
            expected: n,
            actual: b.len(),
            context: "lu_solve vector b".to_string(),
        });
    }
    for &v in a.iter().chain(b.iter()) {
        if !v.is_finite() {
            return Err(AmlgraphError::non_finite("lu_solve"));
        }
    }

    let max_elem = a.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if max_elem == 0.0 {
        return Err(AmlgraphError::invalid_param(
            "A",
            "singular or numerically rank-deficient matrix in lu_solve",
        ));
    }
    let pivot_tol = (n as f64) * 64.0 * f64::EPSILON * max_elem;

    let mut mat = a.to_vec();
    let mut rhs = b.to_vec();

    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = mat[col * n + col].abs();
        for row in (col + 1)..n {
            let val = mat[row * n + col].abs();
            if val > pivot_abs {
                pivot_abs = val;
                pivot_row = row;
            }
        }
        if pivot_abs <= pivot_tol {
            return Err(AmlgraphError::invalid_param(
                "A",
                "singular or numerically rank-deficient matrix in lu_solve",
            ));
        }
        if pivot_row != col {
            for j in col..n {
                mat.swap(col * n + j, pivot_row * n + j);
            }
            rhs.swap(col, pivot_row);
        }
        let pivot = mat[col * n + col];
        let (top_part, bot_part) = mat.split_at_mut((col + 1) * n);
        let pivot_tail = &top_part[col * n + (col + 1)..(col + 1) * n];
        let rhs_col = rhs[col];

        for (offset, row_full) in bot_part.chunks_exact_mut(n).enumerate() {
            let row = col + 1 + offset;
            let factor = row_full[col] / pivot;
            row_full[col] = 0.0;
            let row_tail = &mut row_full[(col + 1)..n];
            let (r_chunks, r_rem) = row_tail.as_chunks_mut::<4>();
            let (p_chunks, p_rem) = pivot_tail.as_chunks::<4>();
            for (rc, pc) in r_chunks.iter_mut().zip(p_chunks.iter()) {
                rc[0] -= factor * pc[0];
                rc[1] -= factor * pc[1];
                rc[2] -= factor * pc[2];
                rc[3] -= factor * pc[3];
            }
            for (rv, &pv) in r_rem.iter_mut().zip(p_rem.iter()) {
                *rv -= factor * pv;
            }
            rhs[row] -= factor * rhs_col;
        }
    }

    let mut x = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let tail_start = row + 1;
        let sum_tail = if tail_start < n {
            dot_neumaier_unchecked(&mat[row * n + tail_start..row * n + n], &x[tail_start..n])
        } else {
            0.0
        };
        x[row] = (rhs[row] - sum_tail) / mat[row * n + row];
    }
    Ok(x)
}

/// Sparse CSR matrix-vector product $\mathbf{y} = \mathbf{A}\mathbf{x}$ writing into a reusable `y` buffer.
pub fn csr_matvec_into(
    row_offsets: &[usize],
    col_indices: &[usize],
    values: &[f64],
    x: &[f64],
    y: &mut [f64],
) -> Result<()> {
    if row_offsets.is_empty() {
        return Err(AmlgraphError::EmptyInput {
            context: "csr_matvec row_offsets".to_string(),
        });
    }
    if col_indices.len() != values.len() {
        return Err(AmlgraphError::DimensionMismatch {
            expected: col_indices.len(),
            actual: values.len(),
            context: "csr_matvec values".to_string(),
        });
    }
    let num_rows = row_offsets.len() - 1;
    if y.len() != num_rows {
        return Err(AmlgraphError::DimensionMismatch {
            expected: num_rows,
            actual: y.len(),
            context: "csr_matvec output y".to_string(),
        });
    }
    let total_nnz = row_offsets[num_rows];
    if total_nnz != col_indices.len() {
        return Err(AmlgraphError::DimensionMismatch {
            expected: total_nnz,
            actual: col_indices.len(),
            context: "csr_matvec nnz".to_string(),
        });
    }

    let x_len = x.len();
    for (row, y_slot) in y.iter_mut().enumerate() {
        let start = row_offsets[row];
        let end = row_offsets[row + 1];
        if start > end || end > total_nnz {
            return Err(AmlgraphError::invalid_param(
                "row_offsets",
                "CSR row offsets must be monotonically non-decreasing within nnz bounds",
            ));
        }
        let cols = &col_indices[start..end];
        let vals = &values[start..end];

        let mut acc0 = NeumaierSum::new();
        let mut acc1 = NeumaierSum::new();
        let mut acc2 = NeumaierSum::new();
        let mut acc3 = NeumaierSum::new();

        let (c_chunks, c_rem) = cols.as_chunks::<4>();
        let (v_chunks, v_rem) = vals.as_chunks::<4>();

        for (cc, vc) in c_chunks.iter().zip(v_chunks.iter()) {
            let (c0, c1, c2, c3) = (cc[0], cc[1], cc[2], cc[3]);
            if c0 >= x_len || c1 >= x_len || c2 >= x_len || c3 >= x_len {
                let bad = [c0, c1, c2, c3]
                    .into_iter()
                    .find(|&c| c >= x_len)
                    .unwrap_or(c0);
                return Err(AmlgraphError::IndexOutOfBounds {
                    index: bad,
                    len: x_len,
                    context: "csr_matvec column".to_string(),
                });
            }
            acc0.add(vc[0] * x[c0]);
            acc1.add(vc[1] * x[c1]);
            acc2.add(vc[2] * x[c2]);
            acc3.add(vc[3] * x[c3]);
        }
        for (&col, &val) in c_rem.iter().zip(v_rem.iter()) {
            let xv = *x.get(col).ok_or_else(|| AmlgraphError::IndexOutOfBounds {
                index: col,
                len: x_len,
                context: "csr_matvec column".to_string(),
            })?;
            acc0.add(val * xv);
        }
        acc0.merge(acc1);
        acc2.merge(acc3);
        acc0.merge(acc2);
        *y_slot = acc0.total();
    }
    Ok(())
}

/// Sparse CSR matrix-vector product $\mathbf{y} = \mathbf{A}\mathbf{x}$ with 4-way unrolled Neumaier summation.
pub fn csr_matvec(
    row_offsets: &[usize],
    col_indices: &[usize],
    values: &[f64],
    x: &[f64],
) -> Result<Vec<f64>> {
    if row_offsets.is_empty() {
        return Err(AmlgraphError::EmptyInput {
            context: "csr_matvec row_offsets".to_string(),
        });
    }
    let mut y = vec![0.0_f64; row_offsets.len() - 1];
    csr_matvec_into(row_offsets, col_indices, values, x, &mut y)?;
    Ok(y)
}

/// Computes the exact $n$-th harmonic number $H(n) = \sum_{k=1}^n 1/k$ using Neumaier summation.
pub fn harmonic_exact(n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let mut acc = NeumaierSum::new();
    for k in (1..=n).rev() {
        acc.add(1.0 / (k as f64));
    }
    acc.total()
}

/// Computes the Euler-Mascheroni asymptotic approximation $H(n) \approx \ln(n) + \gamma$.
#[inline]
pub fn harmonic_euler(n: usize) -> f64 {
    if n == 0 {
        0.0
    } else {
        (n as f64).ln() + EULER_MASCHERONI
    }
}

/// Computes the average unsuccessful BST search path length $c(n)$ (Liu, Ting & Zhou 2008, Eq. 1).
#[inline]
pub fn bst_average_path_length(n: usize, exact_harmonic: bool) -> f64 {
    if n <= 1 {
        0.0
    } else if n == 2 {
        1.0
    } else {
        let nf = n as f64;
        let h = if exact_harmonic {
            harmonic_exact(n - 1)
        } else {
            harmonic_euler(n - 1)
        };
        2.0 * h - (2.0 * ((n - 1) as f64) / nf)
    }
}
