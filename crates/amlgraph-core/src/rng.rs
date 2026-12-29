//! Deterministic zero-dependency pseudorandom number generation and unbiased sampling.
//!
//! Implements [`SplitMix64`] (Steele, Lea & Flood 2014), [`Xoshiro256PlusPlus`]
//! (Blackman & Vigna 2021), Lemire (2019) unbiased bounded integer generation, and
//! Bentley-Floyd (1987) $O(k)$ subsampling without replacement.

use std::collections::HashSet;

use crate::error::{AmlgraphError, Result};

/// SplitMix64 generator used for seed expansion and deterministic per-thread stream derivation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initializes a new SplitMix64 state from a 64-bit seed.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next 64-bit pseudorandom word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// High-quality 256-bit `xoshiro256++` generator (period $2^{256} - 1$).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    /// Constructs a generator by expanding a 64-bit seed via [`SplitMix64`].
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [0_u64; 4];
        for slot in &mut s {
            *slot = sm.next_u64();
        }
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self { s }
    }

    /// Derives an independent deterministic generator stream for parallel worker `stream_id`.
    pub fn derive_stream(master_seed: u64, stream_id: u64) -> Self {
        let mixed = master_seed ^ stream_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut sm = SplitMix64::new(mixed);
        let derived_seed = sm.next_u64() ^ stream_id.rotate_left(17);
        Self::from_seed(derived_seed)
    }

    /// Generates the next 64-bit pseudorandom word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generates a uniform IEEE-754 `f64` in $[0, 1)$ with exact 53-bit significand precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Generates an unbiased integer uniformly in `[0, upper)` using Lemire (2019) rejection sampling.
    pub fn gen_range_usize(&mut self, upper: usize) -> Result<usize> {
        if upper == 0 {
            return Err(AmlgraphError::invalid_param(
                "upper",
                "gen_range_usize requires upper >= 1",
            ));
        }
        if upper == 1 {
            return Ok(0);
        }
        let range = upper as u64;
        let mut x = self.next_u64();
        let mut m = u128::from(x) * u128::from(range);
        let mut l = m as u64;
        if l < range {
            let threshold = range.wrapping_neg() % range;
            while l < threshold {
                x = self.next_u64();
                m = u128::from(x) * u128::from(range);
                l = m as u64;
            }
        }
        Ok((m >> 64) as usize)
    }

    /// Generates a uniform floating-point sample in `[low, high)` for finite `low < high`.
    pub fn gen_range_f64(&mut self, low: f64, high: f64) -> Result<f64> {
        if !low.is_finite() || !high.is_finite() {
            return Err(AmlgraphError::non_finite("gen_range_f64"));
        }
        if low >= high {
            return Err(AmlgraphError::invalid_param(
                "bounds",
                "gen_range_f64 requires low < high",
            ));
        }
        let u = self.next_f64();
        let span = high - low;
        let sample = if span.is_finite() {
            low + u * span
        } else {
            // Avoid overflow when low is near -f64::MAX and high near +f64::MAX.
            let half_low = 0.5 * low;
            let half_high = 0.5 * high;
            2.0 * (half_low + u * (half_high - half_low))
        };
        Ok(sample)
    }

    /// Draws `k` distinct indices uniformly without replacement from `0..population`.
    ///
    /// Uses Floyd's $O(k)$ algorithm when $k \le \text{population} / 4$ (preserving deterministic
    /// draw order independent of hash-table iteration) and partial Fisher-Yates otherwise.
    pub fn sample_without_replacement(
        &mut self,
        population: usize,
        k: usize,
    ) -> Result<Vec<usize>> {
        let mut out = Vec::with_capacity(k);
        let mut seen = HashSet::new();
        let mut pool = Vec::new();
        self.sample_without_replacement_into(population, k, &mut out, &mut seen, &mut pool)?;
        Ok(out)
    }

    /// Zero-allocation workspace variant of [`Self::sample_without_replacement`] producing
    /// bit-identical draws while reusing `out`, `seen`, and `pool_scratch` across iterations.
    pub fn sample_without_replacement_into(
        &mut self,
        population: usize,
        k: usize,
        out: &mut Vec<usize>,
        seen: &mut HashSet<usize>,
        pool_scratch: &mut Vec<usize>,
    ) -> Result<()> {
        if k > population {
            return Err(AmlgraphError::InvalidParameter {
                name: "k".to_string(),
                reason: format!("subsample size {k} exceeds population {population}"),
            });
        }
        out.clear();
        if k == 0 {
            return Ok(());
        }
        out.reserve(k);
        if k.saturating_mul(4) <= population {
            seen.clear();
            seen.reserve(k.saturating_mul(2));
            let start = population - k;
            for j in start..population {
                let t = self.gen_range_usize(j + 1)?;
                let chosen = if seen.insert(t) {
                    t
                } else {
                    seen.insert(j);
                    j
                };
                out.push(chosen);
            }
            Ok(())
        } else {
            pool_scratch.clear();
            pool_scratch.extend(0..population);
            for i in 0..k {
                let offset = self.gen_range_usize(population - i)?;
                pool_scratch.swap(i, i + offset);
            }
            out.extend_from_slice(&pool_scratch[..k]);
            Ok(())
        }
    }

    /// Generates an independent standard normal variate $Z \sim \mathcal{N}(0, 1)$
    /// using the Box-Muller transform.
    pub fn next_standard_normal(&mut self) -> f64 {
        let mut u1 = self.next_f64();
        while u1 <= 0.0 {
            u1 = self.next_f64();
        }
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Generates a normal variate $X \sim \mathcal{N}(\mu, \sigma^2)$.
    pub fn next_normal(&mut self, mean: f64, std_dev: f64) -> Result<f64> {
        if !mean.is_finite() || !std_dev.is_finite() || std_dev < 0.0 {
            return Err(AmlgraphError::invalid_param(
                "normal",
                "requires finite mean and finite non-negative std_dev",
            ));
        }
        Ok(mean + std_dev * self.next_standard_normal())
    }

    /// Generates a Gamma variate $X \sim \mathrm{Gamma}(k, \theta)$ (shape `shape > 0`, scale `scale > 0`)
    /// using Marsaglia & Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(AmlgraphError::invalid_param(
                "shape",
                "Gamma shape must be finite and strictly positive",
            ));
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(AmlgraphError::invalid_param(
                "scale",
                "Gamma scale must be finite and strictly positive",
            ));
        }
        if shape < 1.0 {
            let g = self.next_gamma(shape + 1.0, 1.0)?;
            let mut u = self.next_f64();
            while u <= 0.0 {
                u = self.next_f64();
            }
            return Ok(g * u.powf(1.0 / shape) * scale);
        }

        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_standard_normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let mut u = self.next_f64();
            while u <= 0.0 {
                u = self.next_f64();
            }
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(d * v3 * scale);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v3 + v3.ln()) {
                return Ok(d * v3 * scale);
            }
        }
    }

    /// Generates $\ln X$ where $X \sim \mathrm{Gamma}(\text{shape}, 1)$, immune to underflow
    /// when `shape` is very small (`shape << 1`).
    fn next_log_gamma_unit(&mut self, shape: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(AmlgraphError::invalid_param(
                "shape",
                "Gamma shape must be finite and strictly positive",
            ));
        }
        if shape < 1.0 {
            let g = self.next_gamma(shape + 1.0, 1.0)?;
            let mut u = self.next_f64();
            while u <= 0.0 {
                u = self.next_f64();
            }
            return Ok(g.ln() + u.ln() / shape);
        }
        let g = self.next_gamma(shape, 1.0)?;
        Ok(g.ln())
    }

    /// Generates a Beta variate $X \sim \mathrm{Beta}(\alpha, \beta)$ via ratio of Gamma variates,
    /// falling back to exact log-space evaluation when tiny shapes cause Gamma underflow.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let x = self.next_gamma(alpha, 1.0)?;
        let y = self.next_gamma(beta, 1.0)?;
        let denom = x + y;
        if denom > 0.0 && denom.is_finite() {
            return Ok(x / denom);
        }
        let lx = self.next_log_gamma_unit(alpha)?;
        let ly = self.next_log_gamma_unit(beta)?;
        let m = lx.max(ly);
        let ex = (lx - m).exp();
        let ey = (ly - m).exp();
        Ok(ex / (ex + ey))
    }

    /// Generates a Student-$t$ variate with `df > 0` degrees of freedom.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(AmlgraphError::invalid_param(
                "df",
                "Student-t degrees of freedom must be finite and strictly positive",
            ));
        }
        let z = self.next_standard_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?;
        if chi2 > 0.0 && chi2.is_finite() {
            return Ok(z / (chi2 / df).sqrt());
        }
        let log_chi2 = self.next_log_gamma_unit(0.5 * df)? + std::f64::consts::LN_2;
        let log_denom = 0.5 * (log_chi2 - df.ln());
        Ok(z * (-log_denom).exp())
    }

    /// Generates a Dirichlet probability vector $\mathbf{p} \sim \mathrm{Dirichlet}(\boldsymbol{\alpha})$,
    /// falling back to exact log-sum-exp normalization when tiny $\alpha_i$ cause Gamma underflow.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(AmlgraphError::EmptyInput {
                context: "next_dirichlet".to_string(),
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0_f64;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            draws.push(g);
            sum += g;
        }
        if sum > 0.0 && sum.is_finite() {
            for v in &mut draws {
                *v /= sum;
            }
            return Ok(draws);
        }
        let mut log_draws = Vec::with_capacity(alphas.len());
        let mut max_l = f64::NEG_INFINITY;
        for &a in alphas {
            let lg = self.next_log_gamma_unit(a)?;
            if lg > max_l {
                max_l = lg;
            }
            log_draws.push(lg);
        }
        let mut norm = 0.0_f64;
        for (slot, &lg) in draws.iter_mut().zip(log_draws.iter()) {
            let e = (lg - max_l).exp();
            *slot = e;
            norm += e;
        }
        for v in &mut draws {
            *v /= norm;
        }
        Ok(draws)
    }
}

/// High-quality 256-bit `xoshiro256**` generator (Blackman & Vigna 2021, period $2^{256} - 1$).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
}

impl Xoshiro256StarStar {
    /// Constructs a generator by expanding a 64-bit seed via [`SplitMix64`].
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [0_u64; 4];
        for slot in &mut s {
            *slot = sm.next_u64();
        }
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self { s }
    }

    /// Generates the next 64-bit pseudorandom word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);

        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generates a uniform IEEE-754 `f64` in $[0, 1)$ with exact 53-bit significand precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }
}
