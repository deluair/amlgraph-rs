//! Multi-threaded Liu, Ting & Zhou (2008, ICDM) Isolation Forest anomaly scorer.
//!
//! Reference: `docs/MATH_SPEC.md`, Section 6; Liu, Ting & Zhou (2008, 2012).

use std::collections::HashSet;
use std::thread;

use crate::error::{AmlgraphError, Result};
use crate::linalg::bst_average_path_length;
use crate::rng::Xoshiro256PlusPlus;

/// Harmonic-number evaluation mode for the unsuccessful BST search adjustment $c(n)$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HarmonicMode {
    /// Euler-Mascheroni approximation $H(k) = \ln(k) + \gamma$ (Liu et al. 2008 Eq. 1 & scikit-learn).
    EulerMascheroni,
    /// Exact harmonic sum $H(k) = \sum_{j=1}^k 1/j$ via Neumaier summation.
    ExactHarmonic,
}

/// Configuration for training and scoring a deterministic multi-threaded [`IsolationForest`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IForestConfig {
    /// Number of Isolation Trees $T \ge 1$ (default `200`).
    pub num_trees: usize,
    /// Target subsample size $\psi \ge 2$ per tree (default `256`, clamped to `N`).
    pub subsample_size: usize,
    /// Optional explicit tree depth cap (`None` = $\lceil \log_2 \psi \rceil$).
    pub max_depth: Option<usize>,
    /// Master 64-bit PRNG seed; tree `t` derives an independent stream for thread-invariant determinism.
    pub seed: u64,
    /// Harmonic number evaluation rule for $c(n)$.
    pub harmonic_mode: HarmonicMode,
    /// Optional expected contamination fraction $\eta \in (0, 0.5)$ for quantile thresholding.
    pub contamination: Option<f64>,
    /// Fixed anomaly score threshold $\tau_s \in (0, 1)$ used when `contamination` is `None` (default `0.60`).
    pub score_threshold: f64,
    /// Worker thread count (`0` = automatically use available hardware parallelism).
    pub num_threads: usize,
}

impl Default for IForestConfig {
    fn default() -> Self {
        Self {
            num_trees: 200,
            subsample_size: 256,
            max_depth: None,
            seed: 0xA11F_0AE5_7202_6001,
            harmonic_mode: HarmonicMode::EulerMascheroni,
            contamination: None,
            score_threshold: 0.60,
            num_threads: 0,
        }
    }
}

impl IForestConfig {
    /// Validates Isolation Forest hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if self.num_trees == 0 {
            return Err(AmlgraphError::invalid_param("num_trees", "must be >= 1"));
        }
        if self.subsample_size < 2 {
            return Err(AmlgraphError::invalid_param(
                "subsample_size",
                "must be >= 2 so c(psi) > 0",
            ));
        }
        if matches!(self.max_depth, Some(0)) {
            return Err(AmlgraphError::invalid_param(
                "max_depth",
                "when set, max_depth must be >= 1",
            ));
        }
        if let Some(eta) = self.contamination {
            if !eta.is_finite() || eta <= 0.0 || eta >= 0.5 {
                return Err(AmlgraphError::invalid_param(
                    "contamination",
                    "must lie strictly in (0.0, 0.5)",
                ));
            }
        }
        if !self.score_threshold.is_finite()
            || self.score_threshold <= 0.0
            || self.score_threshold >= 1.0
        {
            return Err(AmlgraphError::invalid_param(
                "score_threshold",
                "must lie strictly in (0.0, 1.0)",
            ));
        }
        Ok(())
    }
}

/// Dense row-major finite `f64` feature matrix $\mathbf{X} \in \mathbb{R}^{N \times p}$.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureMatrix {
    data: Vec<f64>,
    num_rows: usize,
    num_cols: usize,
    column_names: Vec<String>,
}

impl FeatureMatrix {
    /// Constructs a validated dense feature matrix, rejecting shape mismatches and non-finite entries.
    pub fn new(
        data: Vec<f64>,
        num_rows: usize,
        num_cols: usize,
        column_names: Vec<String>,
    ) -> Result<Self> {
        let expected_len = num_rows
            .checked_mul(num_cols)
            .ok_or_else(|| AmlgraphError::invalid_param("shape", "matrix size overflow"))?;
        if data.len() != expected_len {
            return Err(AmlgraphError::DimensionMismatch {
                expected: expected_len,
                actual: data.len(),
                context: "FeatureMatrix::new data".to_string(),
            });
        }
        if !column_names.is_empty() && column_names.len() != num_cols {
            return Err(AmlgraphError::DimensionMismatch {
                expected: num_cols,
                actual: column_names.len(),
                context: "FeatureMatrix::new column_names".to_string(),
            });
        }
        for (idx, &v) in data.iter().enumerate() {
            if !v.is_finite() {
                return Err(AmlgraphError::NonFiniteValue {
                    context: format!("FeatureMatrix::new at flat index {idx}"),
                });
            }
        }
        let names = if column_names.is_empty() {
            (0..num_cols).map(|j| format!("f{j}")).collect()
        } else {
            column_names
        };
        Ok(Self {
            data,
            num_rows,
            num_cols,
            column_names: names,
        })
    }

    /// Number of observations $N$.
    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Number of features $p$.
    #[inline]
    pub fn num_cols(&self) -> usize {
        self.num_cols
    }

    /// Column feature names.
    #[inline]
    pub fn column_names(&self) -> &[String] {
        &self.column_names
    }

    /// Returns row `i` as a contiguous slice of length `num_cols`.
    #[inline]
    pub fn row(&self, row_idx: usize) -> Option<&[f64]> {
        if row_idx >= self.num_rows {
            return None;
        }
        let start = row_idx * self.num_cols;
        Some(&self.data[start..start + self.num_cols])
    }

    /// Returns entry $(i, j)$ if in bounds.
    #[inline]
    pub fn get(&self, row_idx: usize, col_idx: usize) -> Option<f64> {
        if row_idx >= self.num_rows || col_idx >= self.num_cols {
            return None;
        }
        self.data.get(row_idx * self.num_cols + col_idx).copied()
    }

    /// Returns the underlying row-major flat data slice.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }
}

/// Arena-allocated node inside an [`IsolationTree`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IsolationNode {
    /// Internal axis-aligned binary split ($x_q < s$ goes `left`, $x_q \ge s$ goes `right`).
    Internal {
        /// Split feature index $q \in [0, p)$.
        feature_idx: usize,
        /// Split threshold $s$.
        split_value: f64,
        /// Arena index of left child.
        left: usize,
        /// Arena index of right child.
        right: usize,
    },
    /// External leaf storing the count of unsplit subsampled points.
    External {
        /// Subsample leaf cardinality (`>= 1`).
        size: usize,
    },
}

/// A single randomized Isolation Tree (`iTree`) stored in a flat cache-friendly arena.
#[derive(Debug, Clone, PartialEq)]
pub struct IsolationTree {
    /// Flat node arena with root at index `0`.
    pub nodes: Vec<IsolationNode>,
    /// Subsample cardinality $\psi$ used to construct this tree.
    pub subsample_size: usize,
    /// Height limit $h_{\max}$ applied during construction.
    pub max_depth: usize,
}

impl IsolationTree {
    /// Evaluates the path length $h_t(\mathbf{x}) = e_t(\mathbf{x}) + c(\text{size})$ for a single row.
    pub fn path_length(&self, row: &[f64], harmonic_mode: HarmonicMode) -> Result<f64> {
        if self.nodes.is_empty() {
            return Err(AmlgraphError::EmptyInput {
                context: "IsolationTree::path_length".to_string(),
            });
        }
        let exact = matches!(harmonic_mode, HarmonicMode::ExactHarmonic);
        let mut idx = 0_usize;
        let mut depth = 0_usize;
        loop {
            let node = self
                .nodes
                .get(idx)
                .ok_or_else(|| AmlgraphError::IndexOutOfBounds {
                    index: idx,
                    len: self.nodes.len(),
                    context: "IsolationTree node".to_string(),
                })?;
            match *node {
                IsolationNode::External { size } => {
                    return Ok((depth as f64) + bst_average_path_length(size, exact));
                }
                IsolationNode::Internal {
                    feature_idx,
                    split_value,
                    left,
                    right,
                } => {
                    let val =
                        *row.get(feature_idx)
                            .ok_or_else(|| AmlgraphError::IndexOutOfBounds {
                                index: feature_idx,
                                len: row.len(),
                                context: "IsolationTree feature_idx".to_string(),
                            })?;
                    if !val.is_finite() {
                        return Err(AmlgraphError::non_finite("IsolationTree::path_length"));
                    }
                    depth += 1;
                    idx = if val < split_value { left } else { right };
                }
            }
        }
    }
}

/// Output of scoring a [`FeatureMatrix`] with a trained [`IsolationForest`].
#[derive(Debug, Clone, PartialEq)]
pub struct AnomalyReport {
    /// Liu-Ting-Zhou (2008) anomaly scores $s(\mathbf{x}_i, \psi) \in (0, 1]$.
    pub scores: Vec<f64>,
    /// Ensemble mean path lengths $E[h(\mathbf{x}_i)]$.
    pub mean_path_lengths: Vec<f64>,
    /// Boolean anomaly flags (`scores[i] >= threshold_used`).
    pub flagged: Vec<bool>,
    /// Applied decision threshold $\tau_s$.
    pub threshold_used: f64,
    /// Normalization constant $c(\psi)$.
    pub c_psi: f64,
}

impl AnomalyReport {
    /// Returns the top `k` most anomalous rows sorted deterministically by `(score desc, row asc)`.
    pub fn top_k(&self, k: usize) -> Vec<(usize, f64)> {
        if k == 0 || self.scores.is_empty() {
            return Vec::new();
        }
        let mut pairs: Vec<(usize, f64)> = self.scores.iter().copied().enumerate().collect();
        let cmp =
            |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        if k < pairs.len() {
            let _ = pairs.select_nth_unstable_by(k, cmp);
            pairs.truncate(k);
        }
        pairs.sort_by(cmp);
        pairs
    }
}

/// Sentinel `left` index denoting an external leaf inside [`CompactForest`].
const COMPACT_LEAF_SENTINEL: u32 = u32::MAX;
/// Row-tile width keeping `SCORE_ROW_TILE * num_cols * 8` bytes + 4 active trees inside L1d cache.
const SCORE_ROW_TILE: usize = 32;

/// Cache-compact 16-byte node representation with implicit sibling layout (`right == left + 1`)
/// and pre-baked leaf `c(size)` adjustment (4 nodes per 64-byte cache line vs 2.67).
#[derive(Debug, Clone, Copy, PartialEq)]
struct CompactNode {
    /// Split threshold for internal nodes, or precomputed `c(size)` for leaves.
    val: f64,
    /// Left child index in `CompactForest::nodes` (`right` is `left + 1`),
    /// or `COMPACT_LEAF_SENTINEL` for leaves.
    left: u32,
    /// Feature column index for internal nodes.
    feature_idx: u32,
}

/// Flat contiguous arena packing all Isolation Trees into a single `Vec<CompactNode>`
/// for L1/L2 cache locality, branchless sibling traversal, and zero transcendental calls.
#[derive(Debug, Clone, PartialEq)]
struct CompactForest {
    nodes: Vec<CompactNode>,
    tree_roots: Vec<u32>,
}

impl CompactForest {
    fn from_trees(trees: &[IsolationTree], exact_harmonic: bool, max_psi: usize) -> Result<Self> {
        let mut c_lut = Vec::with_capacity(max_psi + 1);
        for sz in 0..=max_psi {
            c_lut.push(bst_average_path_length(sz, exact_harmonic));
        }

        let total_nodes: usize = trees.iter().map(|t| t.nodes.len()).sum();
        if total_nodes >= (COMPACT_LEAF_SENTINEL as usize) {
            return Err(AmlgraphError::invalid_param(
                "forest",
                "total Isolation Forest node count exceeds compact u32 arena limit",
            ));
        }

        let mut nodes = Vec::with_capacity(total_nodes);
        let mut tree_roots = Vec::with_capacity(trees.len());
        let mut work: Vec<(usize, usize)> = Vec::with_capacity(max_psi.saturating_mul(2));

        for tree in trees {
            if tree.nodes.is_empty() {
                continue;
            }
            let root_dst = nodes.len();
            tree_roots.push(root_dst as u32);
            nodes.push(CompactNode {
                val: 0.0,
                left: COMPACT_LEAF_SENTINEL,
                feature_idx: 0,
            });
            work.clear();
            work.push((0_usize, root_dst));

            // Pack each internal node's (left, right) children consecutively at (child_base, child_base + 1)
            // so `right` is implicit and node traversal is branchless (`left + usize::from(!(x < thr))`).
            while let Some((src_idx, dst_idx)) = work.pop() {
                match tree.nodes[src_idx] {
                    IsolationNode::External { size } => {
                        let c_val = c_lut
                            .get(size)
                            .copied()
                            .unwrap_or_else(|| bst_average_path_length(size, exact_harmonic));
                        nodes[dst_idx] = CompactNode {
                            val: c_val,
                            left: COMPACT_LEAF_SENTINEL,
                            feature_idx: 0,
                        };
                    }
                    IsolationNode::Internal {
                        feature_idx,
                        split_value,
                        left,
                        right,
                    } => {
                        let child_base = nodes.len();
                        nodes.push(CompactNode {
                            val: 0.0,
                            left: COMPACT_LEAF_SENTINEL,
                            feature_idx: 0,
                        });
                        nodes.push(CompactNode {
                            val: 0.0,
                            left: COMPACT_LEAF_SENTINEL,
                            feature_idx: 0,
                        });
                        nodes[dst_idx] = CompactNode {
                            val: split_value,
                            left: child_base as u32,
                            feature_idx: feature_idx as u32,
                        };
                        // Push right first so left subtrees remain adjacent in depth-first order.
                        work.push((right, child_base + 1));
                        work.push((left, child_base));
                    }
                }
            }
        }

        Ok(Self { nodes, tree_roots })
    }

    #[inline]
    fn traverse_tree(&self, root: u32, row: &[f64]) -> f64 {
        let nodes = &self.nodes;
        let mut idx = root as usize;
        let mut depth = 0_u32;
        loop {
            let node = nodes[idx];
            if node.left == COMPACT_LEAF_SENTINEL {
                return f64::from(depth) + node.val;
            }
            depth += 1;
            idx = (node.left as usize) + usize::from(row[node.feature_idx as usize] >= node.val);
        }
    }

    /// Lockstep branchless 4-tree traversal hiding L1/L2 load latency via 4x ILP/MLP.
    #[inline]
    fn traverse_4_trees(&self, roots: &[u32; 4], row: &[f64]) -> (f64, f64, f64, f64) {
        let nodes = &self.nodes;
        let mut i0 = roots[0] as usize;
        let mut i1 = roots[1] as usize;
        let mut i2 = roots[2] as usize;
        let mut i3 = roots[3] as usize;
        let mut d0 = 0_u32;
        let mut d1 = 0_u32;
        let mut d2 = 0_u32;
        let mut d3 = 0_u32;

        loop {
            let n0 = nodes[i0];
            let n1 = nodes[i1];
            let n2 = nodes[i2];
            let n3 = nodes[i3];
            if (n0.left & n1.left & n2.left & n3.left) == COMPACT_LEAF_SENTINEL {
                return (
                    f64::from(d0) + n0.val,
                    f64::from(d1) + n1.val,
                    f64::from(d2) + n2.val,
                    f64::from(d3) + n3.val,
                );
            }
            if n0.left != COMPACT_LEAF_SENTINEL {
                d0 += 1;
                i0 = (n0.left as usize) + usize::from(row[n0.feature_idx as usize] >= n0.val);
            }
            if n1.left != COMPACT_LEAF_SENTINEL {
                d1 += 1;
                i1 = (n1.left as usize) + usize::from(row[n1.feature_idx as usize] >= n1.val);
            }
            if n2.left != COMPACT_LEAF_SENTINEL {
                d2 += 1;
                i2 = (n2.left as usize) + usize::from(row[n2.feature_idx as usize] >= n2.val);
            }
            if n3.left != COMPACT_LEAF_SENTINEL {
                d3 += 1;
                i3 = (n3.left as usize) + usize::from(row[n3.feature_idx as usize] >= n3.val);
            }
        }
    }

    /// 4-way unrolled lockstep ensemble mean path length over all packed trees (single-row fast path).
    #[inline]
    fn mean_path_length_4x(&self, row: &[f64]) -> f64 {
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;

        let (chunks, rem) = self.tree_roots.as_chunks::<4>();
        for r in chunks {
            let (h0, h1, h2, h3) = self.traverse_4_trees(r, row);
            s0 += h0;
            s1 += h1;
            s2 += h2;
            s3 += h3;
        }
        for &r in rem {
            s0 += self.traverse_tree(r, row);
        }
        ((s0 + s1) + (s2 + s3)) / (self.tree_roots.len() as f64)
    }
}

/// Deterministic multi-threaded Liu, Ting & Zhou (2008) Isolation Forest ensemble.
#[derive(Debug, Clone, PartialEq)]
pub struct IsolationForest {
    config: IForestConfig,
    num_features: usize,
    effective_subsample_size: usize,
    c_psi: f64,
    inv_c_psi: f64,
    trees: Vec<IsolationTree>,
    compact: CompactForest,
}

impl IsolationForest {
    /// Trains an Isolation Forest ensemble in parallel using `std::thread::scope`.
    pub fn fit(matrix: &FeatureMatrix, config: IForestConfig) -> Result<Self> {
        config.validate()?;
        let n_rows = matrix.num_rows();
        let n_cols = matrix.num_cols();
        if n_rows < 2 {
            return Err(AmlgraphError::InsufficientSampleSize {
                required: 2,
                actual: n_rows,
                context: "IsolationForest::fit".to_string(),
            });
        }
        if n_cols == 0 {
            return Err(AmlgraphError::EmptyInput {
                context: "IsolationForest::fit features".to_string(),
            });
        }

        let psi = config.subsample_size.min(n_rows);
        let max_depth = config.max_depth.unwrap_or_else(|| ceil_log2_usize(psi));
        let exact_harmonic = matches!(config.harmonic_mode, HarmonicMode::ExactHarmonic);
        let c_psi = bst_average_path_length(psi, exact_harmonic);
        let inv_c_psi = 1.0 / c_psi;

        let num_threads = resolve_iforest_threads(config.num_threads, config.num_trees);
        let trees = if num_threads == 1 {
            build_tree_range(matrix, 0, config.num_trees, psi, max_depth, config.seed)?
        } else {
            let chunk_size = config.num_trees.div_ceil(num_threads);
            let mut out_trees = Vec::with_capacity(config.num_trees);
            thread::scope(|scope| -> Result<()> {
                let mut handles = Vec::with_capacity(num_threads);
                let mut start = 0_usize;
                while start < config.num_trees {
                    let end = (start + chunk_size).min(config.num_trees);
                    handles.push(scope.spawn(move || {
                        build_tree_range(matrix, start, end, psi, max_depth, config.seed)
                    }));
                    start = end;
                }
                for handle in handles {
                    let chunk = handle.join().map_err(|_| AmlgraphError::IoError {
                        context: "IsolationForest::fit".to_string(),
                        message: "worker thread terminated unexpectedly".to_string(),
                    })??;
                    out_trees.extend(chunk);
                }
                Ok(())
            })?;
            out_trees
        };

        let compact = CompactForest::from_trees(&trees, exact_harmonic, psi)?;

        Ok(Self {
            config,
            num_features: n_cols,
            effective_subsample_size: psi,
            c_psi,
            inv_c_psi,
            trees,
            compact,
        })
    }

    /// Scores every row in `matrix` in parallel using `std::thread::scope`.
    pub fn score_matrix(&self, matrix: &FeatureMatrix) -> Result<AnomalyReport> {
        if matrix.num_cols() != self.num_features {
            return Err(AmlgraphError::DimensionMismatch {
                expected: self.num_features,
                actual: matrix.num_cols(),
                context: "IsolationForest::score_matrix".to_string(),
            });
        }
        let n_rows = matrix.num_rows();
        if n_rows == 0 {
            return Ok(AnomalyReport {
                scores: Vec::new(),
                mean_path_lengths: Vec::new(),
                flagged: Vec::new(),
                threshold_used: self.config.score_threshold,
                c_psi: self.c_psi,
            });
        }

        let mut scores = vec![0.0_f64; n_rows];
        let mut mean_path_lengths = vec![0.0_f64; n_rows];

        let num_threads = if n_rows < 256 {
            1
        } else {
            resolve_iforest_threads(self.config.num_threads, n_rows)
        };

        let data = matrix.as_slice();
        let n_cols = self.num_features;

        if num_threads == 1 {
            score_row_chunk_compact(self, data, n_cols, 0, &mut scores, &mut mean_path_lengths);
        } else {
            let chunk_size = n_rows.div_ceil(num_threads);
            thread::scope(|scope| {
                for (block_idx, (s_chunk, h_chunk)) in scores
                    .chunks_mut(chunk_size)
                    .zip(mean_path_lengths.chunks_mut(chunk_size))
                    .enumerate()
                {
                    let start = block_idx * chunk_size;
                    scope.spawn(move || {
                        score_row_chunk_compact(self, data, n_cols, start, s_chunk, h_chunk);
                    });
                }
            });
        }

        let threshold_used = match self.config.contamination {
            Some(eta) => quantile_linear(&scores, 1.0 - eta),
            None => self.config.score_threshold,
        };
        let flagged = scores.iter().map(|&s| s >= threshold_used).collect();

        Ok(AnomalyReport {
            scores,
            mean_path_lengths,
            flagged,
            threshold_used,
            c_psi: self.c_psi,
        })
    }

    /// Scores a single observation vector $\mathbf{x} \in \mathbb{R}^p$.
    pub fn score_row(&self, row: &[f64]) -> Result<f64> {
        if row.len() != self.num_features {
            return Err(AmlgraphError::DimensionMismatch {
                expected: self.num_features,
                actual: row.len(),
                context: "IsolationForest::score_row".to_string(),
            });
        }
        for &v in row {
            if !v.is_finite() {
                return Err(AmlgraphError::non_finite("IsolationForest::score_row"));
            }
        }
        let (_, score) = self.eval_row_compact(row);
        Ok(score)
    }

    #[inline]
    fn eval_row_compact(&self, row: &[f64]) -> (f64, f64) {
        let mean_h = self.compact.mean_path_length_4x(row);
        let score = (-mean_h * self.inv_c_psi).exp2();
        (mean_h, score)
    }

    /// Returns the configuration used to train this forest.
    #[inline]
    pub fn config(&self) -> &IForestConfig {
        &self.config
    }

    /// Returns the trained trees.
    #[inline]
    pub fn trees(&self) -> &[IsolationTree] {
        &self.trees
    }

    /// Returns the effective subsample cardinality $\psi = \min(\psi_{\text{cfg}}, N)$.
    #[inline]
    pub fn effective_subsample_size(&self) -> usize {
        self.effective_subsample_size
    }

    /// Returns the BST path normalization constant $c(\psi)$.
    #[inline]
    pub fn c_psi(&self) -> f64 {
        self.c_psi
    }
}

#[inline]
fn ceil_log2_usize(psi: usize) -> usize {
    if psi <= 1 {
        0
    } else {
        (usize::BITS - (psi - 1).leading_zeros()) as usize
    }
}

fn resolve_iforest_threads(requested: usize, work_items: usize) -> usize {
    let avail = if requested == 0 {
        thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    } else {
        requested
    };
    avail.max(1).min(work_items.max(1))
}

fn build_tree_range(
    matrix: &FeatureMatrix,
    start_tree: usize,
    end_tree: usize,
    psi: usize,
    max_depth: usize,
    master_seed: u64,
) -> Result<Vec<IsolationTree>> {
    let n_rows = matrix.num_rows();
    let n_cols = matrix.num_cols();
    let data = matrix.as_slice();
    let mut trees = Vec::with_capacity(end_tree - start_tree);

    // Reusable per-worker workspaces: zero heap allocations across all trees in this worker!
    let mut sample: Vec<usize> = Vec::with_capacity(psi);
    let mut seen: HashSet<usize> = HashSet::with_capacity(psi.saturating_mul(2));
    let mut pool_scratch: Vec<usize> = Vec::new();
    let mut sub_data: Vec<f64> = vec![0.0_f64; psi * n_cols];
    let mut local_indices: Vec<usize> = Vec::with_capacity(psi);
    let mut min_buf: Vec<f64> = vec![0.0_f64; n_cols];
    let mut max_buf: Vec<f64> = vec![0.0_f64; n_cols];
    let mut active_features: Vec<(usize, f64, f64)> = Vec::with_capacity(n_cols);

    for tree_id in start_tree..end_tree {
        let mut rng = Xoshiro256PlusPlus::derive_stream(master_seed, tree_id as u64);
        rng.sample_without_replacement_into(
            n_rows,
            psi,
            &mut sample,
            &mut seen,
            &mut pool_scratch,
        )?;

        // Gather the `psi` subsampled rows once into an L1-cache-resident flat buffer.
        for (local_row, &src_row) in sample.iter().enumerate() {
            let src_start = src_row * n_cols;
            let dst_start = local_row * n_cols;
            sub_data[dst_start..dst_start + n_cols]
                .copy_from_slice(&data[src_start..src_start + n_cols]);
        }
        local_indices.clear();
        local_indices.extend(0..psi);

        let mut nodes = Vec::with_capacity(psi.saturating_mul(2));
        let _ = build_itree_node(
            &sub_data,
            n_cols,
            &mut local_indices,
            0,
            max_depth,
            &mut rng,
            &mut nodes,
            &mut min_buf,
            &mut max_buf,
            &mut active_features,
        )?;
        trees.push(IsolationTree {
            nodes,
            subsample_size: psi,
            max_depth,
        });
    }
    Ok(trees)
}

#[allow(clippy::too_many_arguments)]
fn build_itree_node(
    sub_data: &[f64],
    num_cols: usize,
    indices: &mut [usize],
    depth: usize,
    max_depth: usize,
    rng: &mut Xoshiro256PlusPlus,
    nodes: &mut Vec<IsolationNode>,
    min_buf: &mut [f64],
    max_buf: &mut [f64],
    active_features: &mut Vec<(usize, f64, f64)>,
) -> Result<usize> {
    if depth >= max_depth || indices.len() <= 1 {
        let idx = nodes.len();
        nodes.push(IsolationNode::External {
            size: indices.len(),
        });
        return Ok(idx);
    }

    // Single cache-friendly row-major min/max pass with 4x unrolled column scan.
    let first_row = &sub_data[indices[0] * num_cols..(indices[0] + 1) * num_cols];
    min_buf.copy_from_slice(first_row);
    max_buf.copy_from_slice(first_row);

    for &local_row in &indices[1..] {
        let row = &sub_data[local_row * num_cols..(local_row + 1) * num_cols];
        let (r_chunks, r_rem) = row.as_chunks::<4>();
        let (min_chunks, min_rem) = min_buf.as_chunks_mut::<4>();
        let (max_chunks, max_rem) = max_buf.as_chunks_mut::<4>();
        for ((rc, mnc), mxc) in r_chunks
            .iter()
            .zip(min_chunks.iter_mut())
            .zip(max_chunks.iter_mut())
        {
            if rc[0] < mnc[0] {
                mnc[0] = rc[0];
            }
            if rc[0] > mxc[0] {
                mxc[0] = rc[0];
            }
            if rc[1] < mnc[1] {
                mnc[1] = rc[1];
            }
            if rc[1] > mxc[1] {
                mxc[1] = rc[1];
            }
            if rc[2] < mnc[2] {
                mnc[2] = rc[2];
            }
            if rc[2] > mxc[2] {
                mxc[2] = rc[2];
            }
            if rc[3] < mnc[3] {
                mnc[3] = rc[3];
            }
            if rc[3] > mxc[3] {
                mxc[3] = rc[3];
            }
        }
        for ((&rv, mnv), mxv) in r_rem.iter().zip(min_rem.iter_mut()).zip(max_rem.iter_mut()) {
            if rv < *mnv {
                *mnv = rv;
            }
            if rv > *mxv {
                *mxv = rv;
            }
        }
    }

    active_features.clear();
    for q in 0..num_cols {
        if min_buf[q] < max_buf[q] {
            active_features.push((q, min_buf[q], max_buf[q]));
        }
    }

    if active_features.is_empty() {
        let idx = nodes.len();
        nodes.push(IsolationNode::External {
            size: indices.len(),
        });
        return Ok(idx);
    }

    let pick = rng.gen_range_usize(active_features.len())?;
    let (feature_idx, min_v, max_v) = active_features[pick];
    let mut split_value = rng.gen_range_f64(min_v, max_v)?;

    // IEEE-754 strict partition guard: enforce min_v < split_value <= max_v so both sides are non-empty.
    if split_value <= min_v {
        split_value = min_v.next_up().min(max_v);
    }
    if split_value > max_v {
        split_value = max_v;
    }

    let mut left_end = 0_usize;
    for i in 0..indices.len() {
        let val = sub_data[indices[i] * num_cols + feature_idx];
        if val < split_value {
            indices.swap(left_end, i);
            left_end += 1;
        }
    }

    if left_end == 0 || left_end == indices.len() {
        let idx = nodes.len();
        nodes.push(IsolationNode::External {
            size: indices.len(),
        });
        return Ok(idx);
    }

    let node_idx = nodes.len();
    nodes.push(IsolationNode::External { size: 0 });
    let (left_slice, right_slice) = indices.split_at_mut(left_end);
    let left = build_itree_node(
        sub_data,
        num_cols,
        left_slice,
        depth + 1,
        max_depth,
        rng,
        nodes,
        min_buf,
        max_buf,
        active_features,
    )?;
    let right = build_itree_node(
        sub_data,
        num_cols,
        right_slice,
        depth + 1,
        max_depth,
        rng,
        nodes,
        min_buf,
        max_buf,
        active_features,
    )?;
    nodes[node_idx] = IsolationNode::Internal {
        feature_idx,
        split_value,
        left,
        right,
    };
    Ok(node_idx)
}

fn score_row_chunk_compact(
    forest: &IsolationForest,
    data: &[f64],
    num_cols: usize,
    start_row: usize,
    scores_out: &mut [f64],
    mean_h_out: &mut [f64],
) {
    let total_rows = scores_out.len();
    if total_rows == 0 {
        return;
    }
    let compact = &forest.compact;
    let inv_num_trees = 1.0 / (compact.tree_roots.len() as f64);
    let inv_c_psi = forest.inv_c_psi;
    let (tree_chunks, tree_rem) = compact.tree_roots.as_chunks::<4>();

    // Cache-blocked tiled scoring: keep `tile_len` rows + 4 active trees L1d-resident (~27 KB)
    // instead of streaming the entire forest through L3 for every single row.
    let tile_cap = if num_cols <= 64 { SCORE_ROW_TILE } else { 16 };
    let mut h0 = [0.0_f64; SCORE_ROW_TILE];
    let mut h1 = [0.0_f64; SCORE_ROW_TILE];
    let mut h2 = [0.0_f64; SCORE_ROW_TILE];
    let mut h3 = [0.0_f64; SCORE_ROW_TILE];

    let mut tile_off = 0_usize;
    while tile_off < total_rows {
        let tile_len = (total_rows - tile_off).min(tile_cap);
        let tile_base = (start_row + tile_off) * num_cols;
        let tile_data = &data[tile_base..tile_base + tile_len * num_cols];

        h0[..tile_len].fill(0.0);
        h1[..tile_len].fill(0.0);
        h2[..tile_len].fill(0.0);
        h3[..tile_len].fill(0.0);

        for r_roots in tree_chunks {
            for i in 0..tile_len {
                let row = &tile_data[i * num_cols..(i + 1) * num_cols];
                let (v0, v1, v2, v3) = compact.traverse_4_trees(r_roots, row);
                h0[i] += v0;
                h1[i] += v1;
                h2[i] += v2;
                h3[i] += v3;
            }
        }
        for &root in tree_rem {
            for i in 0..tile_len {
                let row = &tile_data[i * num_cols..(i + 1) * num_cols];
                h0[i] += compact.traverse_tree(root, row);
            }
        }

        let s_slice = &mut scores_out[tile_off..tile_off + tile_len];
        let h_slice = &mut mean_h_out[tile_off..tile_off + tile_len];
        for i in 0..tile_len {
            let mean_h = ((h0[i] + h1[i]) + (h2[i] + h3[i])) * inv_num_trees;
            h_slice[i] = mean_h;
            s_slice[i] = (-mean_h * inv_c_psi).exp2();
        }
        tile_off += tile_len;
    }
}

/// Exact $O(N)$ R-type-7 / NumPy linear-interpolation quantile in `[0, 1]` via quickselect.
fn quantile_linear(values: &[f64], q: f64) -> f64 {
    let mut buf = values.to_vec();
    let n = buf.len();
    if n == 1 {
        return buf[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    let (_, lo_ref, right_part) = buf.select_nth_unstable_by(lo, f64::total_cmp);
    let lo_val = *lo_ref;
    if hi == lo || frac == 0.0 {
        return lo_val;
    }
    let hi_val = right_part
        .iter()
        .copied()
        .min_by(f64::total_cmp)
        .unwrap_or(lo_val);
    lo_val + frac * (hi_val - lo_val)
}
