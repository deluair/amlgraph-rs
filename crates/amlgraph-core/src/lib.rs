//! # `amlgraph-core`
//!
//! Pure base Rust bank payment graph analytics and financial forensics library with
//! **zero external dependencies** (`std` only, including `std::thread::scope` for
//! deterministic multi-core parallelism).
//!
//! ## Core Modules
//! - [`graph`]: Dual CSR + CSC directed weighted transaction multigraph engine.
//! - [`structuring`]: Exact $O(V + E)$ fan-in and fan-out structuring (smurfing) detection near the CTR threshold.
//! - [`motifs`]: Exact bounded-length elementary directed cycle and temporal layering chain detection.
//! - [`pagerank`]: Multi-threaded sparse power-iteration PageRank and Personalized PageRank risk propagation.
//! - [`benford`]: Benford's Law $D_1$, $D_2$, $D_{12}$ Pearson $\chi^2$, Nigrini MAD, $Z$-statistics, and Mantissa Arc Test.
//! - [`iforest`]: Multi-threaded Liu, Ting & Zhou (2008) Isolation Forest anomaly scorer.
//! - [`features`]: Integrated per-account AML feature extraction (Weber et al. 2019 paradigm).
//! - [`linalg`]: Compensated summation, Welford moments, log-sum-exp, and exact special functions.
//! - [`rng`]: Deterministic `SplitMix64` + `Xoshiro256++` PRNG and unbiased sampling.
//! - [`io`]: Zero-dependency RFC-4180 CSV parser/writer and RFC-8259 JSON serializer.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod benford;
pub mod error;
pub mod features;
pub mod graph;
pub mod iforest;
pub mod io;
pub mod linalg;
pub mod motifs;
pub mod pagerank;
pub mod rng;
pub mod structuring;

pub use benford::{
    BenfordAnalyzer, BenfordConfig, BenfordSuiteReport, BenfordTestKind, BenfordTestResult,
    ConformityLevel, DigitStat, MantissaArcResult,
};
pub use error::{AmlgraphError, Result};
pub use features::{AccountFeatureBuilder, FeaturePipelineConfig, AML_FEATURE_NAMES};
pub use graph::{
    GraphBuildOptions, GraphSummary, IndexedTransaction, TransactionGraph, TransactionGraphBuilder,
    TransactionRecord,
};
pub use iforest::{
    AnomalyReport, FeatureMatrix, HarmonicMode, IForestConfig, IsolationForest, IsolationNode,
    IsolationTree,
};
pub use motifs::{
    CycleConfig, CycleMode, CycleReport, DetectedCycle, LayeringChain, LayeringConfig,
    LayeringReport, MotifDetector,
};
pub use pagerank::{
    DanglingPolicy, EdgeWeightMode, PageRankConfig, PageRankResult, PageRankSolver, PprSeed,
    PreparedPageRankGraph,
};
pub use structuring::{
    StructuringAlert, StructuringConfig, StructuringDetector, StructuringPatternKind,
    StructuringReport,
};
