//! Exact $O(V + E)$ fan-in and fan-out structuring (smurfing) motif detection near the CTR threshold.
//!
//! Reference: `docs/MATH_SPEC.md`, Section 2; 31 U.S.C. §§ 5313, 5324.

use std::thread;

use crate::error::{AmlgraphError, Result};
use crate::graph::TransactionGraph;
use crate::linalg::NeumaierSum;

/// Threshold below which a compact L1-resident linear counterparty map beats an $O(V)$ epoch array.
const SMALL_BAND_THRESHOLD: usize = 32;

/// Direction of a detected structuring (smurfing) pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StructuringPatternKind {
    /// Multiple incoming near-threshold transfers converging on one beneficiary account.
    FanIn,
    /// Multiple outgoing near-threshold transfers dispersing from one originator account.
    FanOut,
}

/// Configuration for exact $O(V + E)$ near-threshold structuring detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StructuringConfig {
    /// Statutory Currency Transaction Report (CTR) threshold $\tau_{\mathrm{CTR}}$ (default `$10,000`).
    pub ctr_threshold: f64,
    /// Inclusive lower bound $\tau_{\min}$ of the structuring band (default `$8,000`).
    pub min_amount: f64,
    /// Exclusive upper bound $\tau_{\max}$ of the structuring band (default `$10,000`).
    pub max_amount: f64,
    /// Maximum rolling window width $\Delta t$ in timestamp units (default `86_400` seconds = 24h).
    pub window_seconds: i64,
    /// Minimum number of qualifying band transactions $m_{\min}$ inside the window (default `3`).
    pub min_tx_count: usize,
    /// Minimum number of distinct counterparties $k_{\min}$ inside the window (default `2`).
    pub min_distinct_counterparties: usize,
    /// Minimum aggregate volume $\tau_{\mathrm{agg}}$ inside the window (default `$10,000`).
    pub min_aggregate_amount: f64,
}

impl Default for StructuringConfig {
    fn default() -> Self {
        Self {
            ctr_threshold: 10_000.0,
            min_amount: 8_000.0,
            max_amount: 10_000.0,
            window_seconds: 86_400,
            min_tx_count: 3,
            min_distinct_counterparties: 2,
            min_aggregate_amount: 10_000.0,
        }
    }
}

impl StructuringConfig {
    /// Validates parameter ranges and mathematical invariants.
    pub fn validate(&self) -> Result<()> {
        if !self.ctr_threshold.is_finite() || self.ctr_threshold <= 0.0 {
            return Err(AmlgraphError::invalid_param(
                "ctr_threshold",
                "must be finite and strictly positive",
            ));
        }
        if !self.min_amount.is_finite() || self.min_amount <= 0.0 {
            return Err(AmlgraphError::invalid_param(
                "min_amount",
                "must be finite and strictly positive",
            ));
        }
        if !self.max_amount.is_finite() || self.max_amount <= self.min_amount {
            return Err(AmlgraphError::invalid_param(
                "max_amount",
                "must be finite and strictly greater than min_amount",
            ));
        }
        if self.window_seconds < 0 {
            return Err(AmlgraphError::invalid_param(
                "window_seconds",
                "must be non-negative",
            ));
        }
        if self.min_tx_count < 2 {
            return Err(AmlgraphError::invalid_param(
                "min_tx_count",
                "must be at least 2",
            ));
        }
        if self.min_distinct_counterparties == 0 {
            return Err(AmlgraphError::invalid_param(
                "min_distinct_counterparties",
                "must be at least 1",
            ));
        }
        if !self.min_aggregate_amount.is_finite() || self.min_aggregate_amount <= 0.0 {
            return Err(AmlgraphError::invalid_param(
                "min_aggregate_amount",
                "must be finite and strictly positive",
            ));
        }
        Ok(())
    }
}

/// Canonical peak-window structuring alert for a focal account.
#[derive(Debug, Clone, PartialEq)]
pub struct StructuringAlert {
    /// Focal account vertex index (beneficiary for `FanIn`, originator for `FanOut`).
    pub vertex: usize,
    /// Structuring direction.
    pub kind: StructuringPatternKind,
    /// Earliest transaction timestamp in the peak qualifying window.
    pub window_start: i64,
    /// Latest transaction timestamp in the peak qualifying window.
    pub window_end: i64,
    /// Number of band-qualifying transactions in the peak window.
    pub tx_count: usize,
    /// Number of distinct counterparties in the peak window.
    pub distinct_counterparties: usize,
    /// Compensated total transaction volume in the peak window.
    pub total_amount: f64,
    /// Mean transaction amount in the peak window.
    pub mean_amount: f64,
    /// Composite threshold-proximity and dispersion intensity score $\sigma(S)$.
    pub intensity_score: f64,
    /// Exact count of band-qualifying edges belonging to the union of all triggering windows at `vertex`.
    pub total_qualifying_edges: usize,
    /// Edge IDs participating in the peak qualifying window.
    pub edge_ids: Vec<usize>,
}

/// Complete report from an exact $O(V + E)$ fan-in / fan-out structuring sweep.
#[derive(Debug, Clone, PartialEq)]
pub struct StructuringReport {
    /// Detected fan-in (gather smurfing) alerts, sorted deterministically by intensity desc then vertex asc.
    pub fan_in_alerts: Vec<StructuringAlert>,
    /// Detected fan-out (scatter smurfing) alerts, sorted deterministically by intensity desc then vertex asc.
    pub fan_out_alerts: Vec<StructuringAlert>,
    /// Per-vertex count of fan-in qualifying structuring edges (length $V$).
    pub fan_in_edge_counts: Vec<usize>,
    /// Per-vertex count of fan-out qualifying structuring edges (length $V$).
    pub fan_out_edge_counts: Vec<usize>,
    /// Per-vertex maximum structuring intensity across fan-in and fan-out (length $V$).
    pub max_intensity_per_vertex: Vec<f64>,
    /// Total count of edges falling inside `[min_amount, max_amount)` scanned.
    pub total_band_edges_scanned: usize,
}

/// Exact $O(V + E)$ structuring detector operating on dual CSR/CSC [`TransactionGraph`] slices.
#[derive(Debug, Clone, Copy, Default)]
pub struct StructuringDetector;

impl StructuringDetector {
    /// Executes both fan-in and fan-out structuring sweeps in exact $O(V + E)$ time using
    /// automatic hardware parallelism.
    pub fn detect(
        graph: &TransactionGraph,
        config: &StructuringConfig,
    ) -> Result<StructuringReport> {
        Self::detect_with_threads(graph, config, 0)
    }

    /// Executes both fan-in and fan-out structuring sweeps in exact $O(V + E)$ time across
    /// `num_threads` (`0` = automatically use available hardware parallelism) with bit-identical
    /// thread invariance.
    pub fn detect_with_threads(
        graph: &TransactionGraph,
        config: &StructuringConfig,
        num_threads: usize,
    ) -> Result<StructuringReport> {
        config.validate()?;
        let n = graph.num_vertices();
        if n == 0 {
            return Err(AmlgraphError::EmptyGraph {
                context: "StructuringDetector::detect".to_string(),
            });
        }

        let threads = resolve_structuring_threads(num_threads, n);

        let mut fan_in_edge_counts = vec![0_usize; n];
        let mut fan_out_edge_counts = vec![0_usize; n];
        let mut max_intensity_per_vertex = vec![0.0_f64; n];

        let all_amounts = graph.all_amounts();
        let all_timestamps = graph.all_timestamps();
        let in_offsets = graph.in_offsets_slice();
        let in_edge_ids = graph.in_edge_ids_slice();
        let in_sources = graph.in_sources_slice();
        let out_offsets = graph.out_offsets_slice();
        let out_edge_ids = graph.out_edge_ids_slice();
        let out_targets = graph.out_targets_slice();

        let (mut fan_in_alerts, mut fan_out_alerts, total_band_edges_scanned) = if threads <= 1 {
            let mut ws = StructuringWorkspace::new();
            let (fi_alerts, scanned) = sweep_vertex_range(
                0,
                n,
                n,
                StructuringPatternKind::FanIn,
                in_offsets,
                in_edge_ids,
                in_sources,
                all_amounts,
                all_timestamps,
                config,
                &mut fan_in_edge_counts,
                &mut max_intensity_per_vertex,
                &mut ws,
            );
            let (fo_alerts, _) = sweep_vertex_range(
                0,
                n,
                n,
                StructuringPatternKind::FanOut,
                out_offsets,
                out_edge_ids,
                out_targets,
                all_amounts,
                all_timestamps,
                config,
                &mut fan_out_edge_counts,
                &mut max_intensity_per_vertex,
                &mut ws,
            );
            (fi_alerts, fo_alerts, scanned)
        } else {
            let chunk_size = n.div_ceil(threads);
            let mut fi_all = Vec::new();
            let mut fo_all = Vec::new();
            let mut scanned_total = 0_usize;

            thread::scope(|scope| -> Result<()> {
                let mut handles = Vec::with_capacity(threads);
                let mut rem_fi: &mut [usize] = &mut fan_in_edge_counts;
                let mut rem_fo: &mut [usize] = &mut fan_out_edge_counts;
                let mut rem_max: &mut [f64] = &mut max_intensity_per_vertex;
                let mut v_start = 0_usize;

                while v_start < n {
                    let v_end = (v_start + chunk_size).min(n);
                    let len = v_end - v_start;
                    let (fi_part, next_fi) = rem_fi.split_at_mut(len);
                    let (fo_part, next_fo) = rem_fo.split_at_mut(len);
                    let (max_part, next_max) = rem_max.split_at_mut(len);
                    rem_fi = next_fi;
                    rem_fo = next_fo;
                    rem_max = next_max;

                    handles.push(scope.spawn(move || {
                        let mut ws = StructuringWorkspace::new();
                        let (fi_alerts, scanned) = sweep_vertex_range(
                            v_start,
                            v_end,
                            n,
                            StructuringPatternKind::FanIn,
                            in_offsets,
                            in_edge_ids,
                            in_sources,
                            all_amounts,
                            all_timestamps,
                            config,
                            fi_part,
                            max_part,
                            &mut ws,
                        );
                        let (fo_alerts, _) = sweep_vertex_range(
                            v_start,
                            v_end,
                            n,
                            StructuringPatternKind::FanOut,
                            out_offsets,
                            out_edge_ids,
                            out_targets,
                            all_amounts,
                            all_timestamps,
                            config,
                            fo_part,
                            max_part,
                            &mut ws,
                        );
                        (fi_alerts, fo_alerts, scanned)
                    }));
                    v_start = v_end;
                }

                for handle in handles {
                    let (fi_alerts, fo_alerts, scanned) =
                        handle.join().map_err(|_| AmlgraphError::IoError {
                            context: "StructuringDetector::detect".to_string(),
                            message: "worker thread terminated unexpectedly".to_string(),
                        })?;
                    fi_all.extend(fi_alerts);
                    fo_all.extend(fo_alerts);
                    scanned_total += scanned;
                }
                Ok(())
            })?;

            (fi_all, fo_all, scanned_total)
        };

        let sort_alerts = |a: &StructuringAlert, b: &StructuringAlert| {
            b.intensity_score
                .total_cmp(&a.intensity_score)
                .then_with(|| a.vertex.cmp(&b.vertex))
        };
        fan_in_alerts.sort_by(sort_alerts);
        fan_out_alerts.sort_by(sort_alerts);

        Ok(StructuringReport {
            fan_in_alerts,
            fan_out_alerts,
            fan_in_edge_counts,
            fan_out_edge_counts,
            max_intensity_per_vertex,
            total_band_edges_scanned,
        })
    }
}

fn resolve_structuring_threads(requested: usize, num_vertices: usize) -> usize {
    if num_vertices < 4096 {
        return 1;
    }
    let avail = if requested == 0 {
        thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    } else {
        requested
    };
    avail.max(1).min(num_vertices / 1024).max(1)
}

struct StructuringWorkspace {
    band_buf: Vec<BandEdge>,
    queue: SlidingNeumaierQueue,
    small_cps: Vec<(usize, u32)>,
    cp_epoch: Vec<u32>,
    cp_count: Vec<u32>,
    epoch: u32,
}

impl StructuringWorkspace {
    fn new() -> Self {
        Self {
            band_buf: Vec::with_capacity(64),
            queue: SlidingNeumaierQueue::new(),
            small_cps: Vec::with_capacity(SMALL_BAND_THRESHOLD),
            cp_epoch: Vec::new(),
            cp_count: Vec::new(),
            epoch: 0,
        }
    }

    fn ensure_epoch_tables(&mut self, num_vertices: usize) {
        if self.cp_epoch.len() < num_vertices {
            self.cp_epoch.resize(num_vertices, 0);
            self.cp_count.resize(num_vertices, 0);
        }
        if self.epoch == u32::MAX {
            self.cp_epoch.fill(0);
            self.epoch = 1;
        } else {
            self.epoch += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sweep_vertex_range(
    v_start: usize,
    v_end: usize,
    total_vertices: usize,
    kind: StructuringPatternKind,
    offsets: &[usize],
    edge_ids: &[usize],
    counterparties: &[usize],
    all_amounts: &[f64],
    all_timestamps: &[i64],
    config: &StructuringConfig,
    edge_counts_out: &mut [usize],
    max_intensity_out: &mut [f64],
    ws: &mut StructuringWorkspace,
) -> (Vec<StructuringAlert>, usize) {
    let mut alerts = Vec::new();
    let mut scanned = 0_usize;
    let min_amount = config.min_amount;
    let max_amount = config.max_amount;
    let min_tx = config.min_tx_count;

    for (local_idx, v) in (v_start..v_end).enumerate() {
        let start = offsets[v];
        let end = offsets[v + 1];
        if end - start < min_tx {
            // Still count band edges on Fan-In pass for exact `total_band_edges_scanned`.
            if kind == StructuringPatternKind::FanIn {
                for &eid in &edge_ids[start..end] {
                    let amount = all_amounts[eid];
                    if amount >= min_amount && amount < max_amount {
                        scanned += 1;
                    }
                }
            }
            continue;
        }

        ws.band_buf.clear();
        for (&eid, &cp) in edge_ids[start..end]
            .iter()
            .zip(counterparties[start..end].iter())
        {
            let amount = all_amounts[eid];
            if amount >= min_amount && amount < max_amount {
                scanned += 1;
                ws.band_buf.push(BandEdge {
                    edge_id: eid,
                    counterparty: cp,
                    amount,
                    timestamp: all_timestamps[eid],
                });
            }
        }
        if ws.band_buf.len() < min_tx {
            continue;
        }

        let alert = if ws.band_buf.len() <= SMALL_BAND_THRESHOLD {
            scan_vertex_windows_small(
                v,
                kind,
                &ws.band_buf,
                config,
                &mut ws.small_cps,
                &mut ws.queue,
            )
        } else {
            ws.ensure_epoch_tables(total_vertices);
            scan_vertex_windows_large(
                v,
                kind,
                &ws.band_buf,
                config,
                ws.epoch,
                &mut ws.cp_epoch,
                &mut ws.cp_count,
                &mut ws.queue,
            )
        };

        if let Some(alert) = alert {
            edge_counts_out[local_idx] = alert.total_qualifying_edges;
            if alert.intensity_score > max_intensity_out[local_idx] {
                max_intensity_out[local_idx] = alert.intensity_score;
            }
            alerts.push(alert);
        }
    }

    (alerts, scanned)
}

#[derive(Debug, Clone, Copy)]
struct BandEdge {
    edge_id: usize,
    counterparty: usize,
    amount: f64,
    timestamp: i64,
}

#[derive(Debug, Clone, Copy)]
struct PeakCandidate {
    left: usize,
    right: usize,
    total_amount: f64,
    tx_count: usize,
    distinct_cp: usize,
    span: i128,
    start_ts: i64,
}

/// Amortized $O(1)$ two-stack queue maintaining an exact Neumaier-compensated sliding sum
/// without floating-point subtraction or catastrophic cancellation.
struct SlidingNeumaierQueue {
    front: Vec<(f64, NeumaierSum)>,
    back: Vec<(f64, NeumaierSum)>,
}

impl SlidingNeumaierQueue {
    fn new() -> Self {
        Self {
            front: Vec::new(),
            back: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.front.clear();
        self.back.clear();
    }

    fn push(&mut self, val: f64) {
        let mut acc = self.back.last().map(|&(_, s)| s).unwrap_or_default();
        acc.add(val);
        self.back.push((val, acc));
    }

    fn pop(&mut self) {
        if self.front.is_empty() {
            let mut acc = NeumaierSum::new();
            while let Some((v, _)) = self.back.pop() {
                acc.add(v);
                self.front.push((v, acc));
            }
        }
        let _ = self.front.pop();
    }

    fn total(&self) -> f64 {
        let mut combined = self.front.last().map(|&(_, s)| s).unwrap_or_default();
        if let Some(&(_, back_sum)) = self.back.last() {
            combined.merge(back_sum);
        }
        combined.total()
    }
}

/// Fast-path $O(k)$ sliding-window scanner for vertices with `band_edges.len() <= SMALL_BAND_THRESHOLD`.
/// Keeps all counterparty counts inside a tiny L1-resident slice with zero `O(V)` memory touches.
fn scan_vertex_windows_small(
    vertex: usize,
    kind: StructuringPatternKind,
    band_edges: &[BandEdge],
    config: &StructuringConfig,
    small_cps: &mut Vec<(usize, u32)>,
    queue: &mut SlidingNeumaierQueue,
) -> Option<StructuringAlert> {
    queue.clear();
    small_cps.clear();
    let max_span = i128::from(config.window_seconds);

    let mut left = 0_usize;
    let mut distinct_cp = 0_usize;
    let mut best: Option<PeakCandidate> = None;

    let mut union_count = 0_usize;
    let mut active_union: Option<(usize, usize)> = None;

    for (right, edge) in band_edges.iter().enumerate() {
        let cp_r = edge.counterparty;
        if let Some((_, cnt)) = small_cps.iter_mut().find(|(id, _)| *id == cp_r) {
            if *cnt == 0 {
                distinct_cp += 1;
            }
            *cnt += 1;
        } else {
            small_cps.push((cp_r, 1));
            distinct_cp += 1;
        }
        queue.push(edge.amount);

        while i128::from(edge.timestamp) - i128::from(band_edges[left].timestamp) > max_span {
            let cp_l = band_edges[left].counterparty;
            if let Some((_, cnt)) = small_cps.iter_mut().find(|(id, _)| *id == cp_l) {
                *cnt -= 1;
                if *cnt == 0 {
                    distinct_cp -= 1;
                }
            }
            queue.pop();
            left += 1;
        }

        let tx_count = right - left + 1;
        if tx_count < config.min_tx_count || distinct_cp < config.min_distinct_counterparties {
            continue;
        }

        let raw_sum = queue.total();
        if raw_sum < config.min_aggregate_amount * (1.0 - 1.0e-12) {
            continue;
        }
        let win_sum = if raw_sum <= config.min_aggregate_amount * (1.0 + 1.0e-12) {
            let mut exact = NeumaierSum::new();
            for be in &band_edges[left..=right] {
                exact.add(be.amount);
            }
            exact.total()
        } else {
            raw_sum
        };
        if win_sum < config.min_aggregate_amount {
            continue;
        }

        match active_union {
            Some((u_start, u_end)) if left <= u_end + 1 => {
                active_union = Some((u_start, u_end.max(right)));
            }
            Some((u_start, u_end)) => {
                union_count += u_end - u_start + 1;
                active_union = Some((left, right));
            }
            None => {
                active_union = Some((left, right));
            }
        }

        let start_ts = band_edges[left].timestamp;
        let span = i128::from(edge.timestamp) - i128::from(start_ts);
        let cand = PeakCandidate {
            left,
            right,
            total_amount: win_sum,
            tx_count,
            distinct_cp,
            span,
            start_ts,
        };
        if best.is_none_or(|prev| is_better_peak(cand, prev)) {
            best = Some(cand);
        }
    }

    if let Some((u_start, u_end)) = active_union {
        union_count += u_end - u_start + 1;
    }

    finalize_structuring_alert(vertex, kind, band_edges, config, best?, union_count)
}

/// Exact $O(d)$ epoch-stamped sliding-window scanner for high-degree hubs (`band_edges.len() > SMALL_BAND_THRESHOLD`).
#[allow(clippy::too_many_arguments)]
fn scan_vertex_windows_large(
    vertex: usize,
    kind: StructuringPatternKind,
    band_edges: &[BandEdge],
    config: &StructuringConfig,
    epoch: u32,
    cp_epoch: &mut [u32],
    cp_count: &mut [u32],
    queue: &mut SlidingNeumaierQueue,
) -> Option<StructuringAlert> {
    queue.clear();
    let max_span = i128::from(config.window_seconds);

    let mut left = 0_usize;
    let mut distinct_cp = 0_usize;
    let mut best: Option<PeakCandidate> = None;

    let mut union_count = 0_usize;
    let mut active_union: Option<(usize, usize)> = None;

    for (right, edge) in band_edges.iter().enumerate() {
        let cp_r = edge.counterparty;
        if cp_epoch[cp_r] != epoch {
            cp_epoch[cp_r] = epoch;
            cp_count[cp_r] = 1;
            distinct_cp += 1;
        } else {
            if cp_count[cp_r] == 0 {
                distinct_cp += 1;
            }
            cp_count[cp_r] += 1;
        }
        queue.push(edge.amount);

        while i128::from(edge.timestamp) - i128::from(band_edges[left].timestamp) > max_span {
            let cp_l = band_edges[left].counterparty;
            cp_count[cp_l] -= 1;
            if cp_count[cp_l] == 0 {
                distinct_cp -= 1;
            }
            queue.pop();
            left += 1;
        }

        let tx_count = right - left + 1;
        if tx_count < config.min_tx_count || distinct_cp < config.min_distinct_counterparties {
            continue;
        }

        let raw_sum = queue.total();
        if raw_sum < config.min_aggregate_amount * (1.0 - 1.0e-12) {
            continue;
        }
        let win_sum = if raw_sum <= config.min_aggregate_amount * (1.0 + 1.0e-12) {
            let mut exact = NeumaierSum::new();
            for be in &band_edges[left..=right] {
                exact.add(be.amount);
            }
            exact.total()
        } else {
            raw_sum
        };
        if win_sum < config.min_aggregate_amount {
            continue;
        }

        match active_union {
            Some((u_start, u_end)) if left <= u_end + 1 => {
                active_union = Some((u_start, u_end.max(right)));
            }
            Some((u_start, u_end)) => {
                union_count += u_end - u_start + 1;
                active_union = Some((left, right));
            }
            None => {
                active_union = Some((left, right));
            }
        }

        let start_ts = band_edges[left].timestamp;
        let span = i128::from(edge.timestamp) - i128::from(start_ts);
        let cand = PeakCandidate {
            left,
            right,
            total_amount: win_sum,
            tx_count,
            distinct_cp,
            span,
            start_ts,
        };
        if best.is_none_or(|prev| is_better_peak(cand, prev)) {
            best = Some(cand);
        }
    }

    if let Some((u_start, u_end)) = active_union {
        union_count += u_end - u_start + 1;
    }

    finalize_structuring_alert(vertex, kind, band_edges, config, best?, union_count)
}

fn finalize_structuring_alert(
    vertex: usize,
    kind: StructuringPatternKind,
    band_edges: &[BandEdge],
    config: &StructuringConfig,
    peak: PeakCandidate,
    union_count: usize,
) -> Option<StructuringAlert> {
    let slice = &band_edges[peak.left..=peak.right];

    // Direct chronological Neumaier pass over the winning peak window for exact reporting.
    let band_width = config.max_amount - config.min_amount;
    let mut sum_amount = NeumaierSum::new();
    let mut sum_proximity = NeumaierSum::new();
    let mut edge_ids = Vec::with_capacity(slice.len());

    for e in slice {
        sum_amount.add(e.amount);
        sum_proximity.add((e.amount - config.min_amount) / band_width);
        edge_ids.push(e.edge_id);
    }

    let total_amount = sum_amount.total();
    let c = slice.len() as f64;
    let k = peak.distinct_cp as f64;
    let mean_amount = total_amount / c;
    let mean_proximity = sum_proximity.total() / c;
    let intensity_score =
        (total_amount / config.ctr_threshold) * (0.5 + 0.5 * mean_proximity) * (k / c);

    Some(StructuringAlert {
        vertex,
        kind,
        window_start: slice[0].timestamp,
        window_end: slice[slice.len() - 1].timestamp,
        tx_count: slice.len(),
        distinct_counterparties: peak.distinct_cp,
        total_amount,
        mean_amount,
        intensity_score,
        total_qualifying_edges: union_count,
        edge_ids,
    })
}

#[inline]
fn is_better_peak(cand: PeakCandidate, best: PeakCandidate) -> bool {
    match cand.total_amount.total_cmp(&best.total_amount) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => match cand.tx_count.cmp(&best.tx_count) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => match cand.distinct_cp.cmp(&best.distinct_cp) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Less => false,
                std::cmp::Ordering::Equal => match cand.span.cmp(&best.span) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Greater => false,
                    std::cmp::Ordering::Equal => cand.start_ts < best.start_ts,
                },
            },
        },
    }
}
