//! Structured error types for `amlgraph-core`.
//!
//! All library entry points return [`Result<T>`] and never panic via `unwrap()` or `expect()`.

use std::error::Error;
use std::fmt;

/// Convenience result alias for all `amlgraph-core` operations.
pub type Result<T> = std::result::Result<T, AmlgraphError>;

/// Exhaustive error taxonomy for graph construction, numerical linear algebra,
/// statistical forensics, I/O parsing, and anomaly detection.
#[derive(Debug, Clone, PartialEq)]
pub enum AmlgraphError {
    /// A configuration parameter or argument failed domain validation.
    InvalidParameter {
        /// Parameter name.
        name: String,
        /// Explanation of why the value is invalid.
        reason: String,
    },
    /// An IEEE-754 floating-point input was `NaN`, `+inf`, or `-inf`.
    NonFiniteValue {
        /// Contextual location where the non-finite value occurred.
        context: String,
    },
    /// Input dataset, vector, or series was empty where at least one element is required.
    EmptyInput {
        /// Contextual description of the empty input.
        context: String,
    },
    /// Graph has zero vertices or lacks required structure for the requested operation.
    EmptyGraph {
        /// Contextual operation name.
        context: String,
    },
    /// Two vectors, matrices, or index spaces have incompatible dimensions.
    DimensionMismatch {
        /// Expected length or shape description.
        expected: usize,
        /// Actual length or shape description.
        actual: usize,
        /// Contextual location of the mismatch.
        context: String,
    },
    /// A vertex or edge index fell outside valid graph bounds.
    IndexOutOfBounds {
        /// Provided index.
        index: usize,
        /// Exclusive upper bound (`len`).
        len: usize,
        /// Contextual entity kind (e.g., `"vertex"`, `"edge"`).
        context: String,
    },
    /// An external account identifier was not found in the graph dictionary.
    UnknownAccount {
        /// Missing account identifier.
        account_id: String,
    },
    /// An iterative numerical method failed to converge within its iteration budget.
    ConvergenceFailure {
        /// Algorithm identifier (e.g., `"pagerank"`, `"incomplete_gamma"`).
        algorithm: String,
        /// Number of iterations executed before aborting.
        iterations: usize,
        /// Final residual norm or step change.
        residual: f64,
    },
    /// Input dataset did not contain enough valid observations for statistical estimation.
    InsufficientSampleSize {
        /// Minimum required valid sample size.
        required: usize,
        /// Observed valid sample size.
        actual: usize,
        /// Contextual estimator name.
        context: String,
    },
    /// CSV, JSON, or numeric parsing failure.
    ParseError {
        /// 1-based line number when applicable (`0` if not line-oriented).
        line: usize,
        /// Diagnostic description.
        message: String,
    },
    /// Filesystem or stream I/O error captured as a deterministic string message.
    IoError {
        /// Contextual path or operation.
        context: String,
        /// Underlying OS error description.
        message: String,
    },
    /// Domain algorithm scaffold stub awaiting full implementation.
    NotImplemented {
        /// Qualified function or estimator name.
        feature: &'static str,
    },
}

impl AmlgraphError {
    /// Constructs an [`AmlgraphError::InvalidParameter`] error.
    pub fn invalid_param(name: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::InvalidParameter {
            name: name.into(),
            reason: reason.into(),
        }
    }

    /// Constructs an [`AmlgraphError::NonFiniteValue`] error.
    pub fn non_finite(context: impl Into<String>) -> Self {
        Self::NonFiniteValue {
            context: context.into(),
        }
    }

    /// Constructs an [`AmlgraphError::IoError`] from a [`std::io::Error`].
    pub fn from_io(context: impl Into<String>, err: std::io::Error) -> Self {
        Self::IoError {
            context: context.into(),
            message: err.to_string(),
        }
    }
}

impl fmt::Display for AmlgraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { name, reason } => {
                write!(f, "invalid parameter `{name}`: {reason}")
            }
            Self::NonFiniteValue { context } => {
                write!(f, "non-finite floating-point value in {context}")
            }
            Self::EmptyInput { context } => {
                write!(f, "empty input in {context}")
            }
            Self::EmptyGraph { context } => {
                write!(f, "empty graph in {context}")
            }
            Self::DimensionMismatch {
                expected,
                actual,
                context,
            } => {
                write!(
                    f,
                    "dimension mismatch in {context}: expected {expected}, got {actual}"
                )
            }
            Self::IndexOutOfBounds {
                index,
                len,
                context,
            } => {
                write!(
                    f,
                    "index out of bounds in {context}: index {index} >= len {len}"
                )
            }
            Self::UnknownAccount { account_id } => {
                write!(f, "unknown account identifier: `{account_id}`")
            }
            Self::ConvergenceFailure {
                algorithm,
                iterations,
                residual,
            } => {
                write!(
                    f,
                    "{algorithm} failed to converge after {iterations} iterations (residual={residual:.3e})"
                )
            }
            Self::InsufficientSampleSize {
                required,
                actual,
                context,
            } => {
                write!(
                    f,
                    "insufficient sample size in {context}: need at least {required}, got {actual}"
                )
            }
            Self::ParseError { line, message } => {
                if *line > 0 {
                    write!(f, "parse error at line {line}: {message}")
                } else {
                    write!(f, "parse error: {message}")
                }
            }
            Self::IoError { context, message } => {
                write!(f, "I/O error in {context}: {message}")
            }
            Self::NotImplemented { feature } => {
                write!(
                    f,
                    "feature `{feature}` is scaffolded but not yet implemented"
                )
            }
        }
    }
}

impl Error for AmlgraphError {}
