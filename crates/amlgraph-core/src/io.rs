//! Zero-dependency RFC-4180 CSV parser/writer and RFC-8259 deterministic JSON serializer.
//!
//! Optimized with reusable line/field workspaces so multi-million-row CSV streams run with
//! zero per-row heap allocations.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::error::{AmlgraphError, Result};
use crate::graph::{
    GraphBuildOptions, TransactionGraph, TransactionGraphBuilder, TransactionRecord,
};
use crate::iforest::FeatureMatrix;

const IO_BUF_CAPACITY: usize = 256 * 1024;

#[derive(Debug, Clone, Copy)]
struct FieldSpan {
    start: usize,
    end: usize,
    in_unescaped: bool,
}

/// Zero-allocation reusable workspace for streaming RFC-4180 CSV records.
struct CsvLineWorkspace {
    line_buf: String,
    unescaped: String,
    spans: Vec<FieldSpan>,
}

impl CsvLineWorkspace {
    fn new() -> Self {
        Self {
            line_buf: String::with_capacity(256),
            unescaped: String::with_capacity(128),
            spans: Vec::with_capacity(32),
        }
    }

    /// Reads the next physical line into `self.line_buf`, returning `Ok(false)` at EOF.
    #[inline]
    fn next_raw_line<R: BufRead>(&mut self, reader: &mut R, context: &str) -> Result<bool> {
        self.line_buf.clear();
        let n = reader
            .read_line(&mut self.line_buf)
            .map_err(|e| AmlgraphError::from_io(context, e))?;
        Ok(n > 0)
    }

    /// Returns `true` if the current `line_buf` consists solely of ASCII whitespace.
    #[inline]
    fn is_blank(&self) -> bool {
        self.line_buf.trim().is_empty()
    }

    /// Parses `self.line_buf` into borrowed field spans according to RFC-4180.
    #[inline]
    fn parse_current_line(&mut self, line_num: usize) -> Result<usize> {
        self.spans.clear();
        self.unescaped.clear();

        let mut trimmed = self.line_buf.as_str();
        if line_num == 1 {
            if let Some(s) = trimmed.strip_prefix('\u{FEFF}') {
                trimmed = s;
            }
        }
        if let Some(s) = trimmed.strip_suffix('\n') {
            trimmed = s;
        }
        if let Some(s) = trimmed.strip_suffix('\r') {
            trimmed = s;
        }
        let base_offset = trimmed.as_ptr() as usize - self.line_buf.as_ptr() as usize;
        let bytes = trimmed.as_bytes();

        // Fast path: line contains no double-quote byte (true for >99.9% of numeric/edge rows).
        if !bytes.contains(&b'"') {
            let mut start = 0_usize;
            for (i, &b) in bytes.iter().enumerate() {
                if b == b',' {
                    self.spans.push(FieldSpan {
                        start: base_offset + start,
                        end: base_offset + i,
                        in_unescaped: false,
                    });
                    start = i + 1;
                }
            }
            self.spans.push(FieldSpan {
                start: base_offset + start,
                end: base_offset + bytes.len(),
                in_unescaped: false,
            });
            return Ok(self.spans.len());
        }

        // Full RFC-4180 quoted-field state machine writing into `self.unescaped`.
        let mut in_quotes = false;
        let mut field_started = false;
        let mut u_start = 0_usize;
        let mut chars = trimmed.chars().peekable();

        while let Some(ch) = chars.next() {
            if in_quotes {
                if ch == '"' {
                    if chars.peek() == Some(&'"') {
                        let _ = chars.next();
                        self.unescaped.push('"');
                    } else {
                        in_quotes = false;
                    }
                } else {
                    self.unescaped.push(ch);
                }
            } else {
                match ch {
                    ',' => {
                        let u_end = self.unescaped.len();
                        self.spans.push(FieldSpan {
                            start: u_start,
                            end: u_end,
                            in_unescaped: true,
                        });
                        u_start = u_end;
                        field_started = false;
                    }
                    '"' if !field_started => {
                        in_quotes = true;
                        field_started = true;
                    }
                    _ => {
                        self.unescaped.push(ch);
                        field_started = true;
                    }
                }
            }
        }

        if in_quotes {
            return Err(AmlgraphError::ParseError {
                line: line_num,
                message: "unterminated quoted CSV field".to_string(),
            });
        }

        let u_end = self.unescaped.len();
        self.spans.push(FieldSpan {
            start: u_start,
            end: u_end,
            in_unescaped: true,
        });
        Ok(self.spans.len())
    }

    /// Borrows parsed field `idx` with zero heap allocation.
    #[inline]
    fn field(&self, idx: usize) -> Option<&str> {
        let span = self.spans.get(idx)?;
        if span.in_unescaped {
            self.unescaped.get(span.start..span.end)
        } else {
            self.line_buf.get(span.start..span.end)
        }
    }
}

/// Parses a single RFC-4180 CSV line supporting quoted fields and escaped `""` quotes.
pub fn parse_csv_line(line: &str, line_num: usize) -> Result<Vec<String>> {
    let mut ws = CsvLineWorkspace::new();
    ws.line_buf.push_str(line);
    let count = ws.parse_current_line(line_num)?;
    let mut fields = Vec::with_capacity(count);
    for i in 0..count {
        fields.push(ws.field(i).unwrap_or("").to_string());
    }
    Ok(fields)
}

/// Reads only the header row (line 1) of a CSV file.
pub fn inspect_csv_headers<P: AsRef<Path>>(path: P) -> Result<Vec<String>> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref)
        .map_err(|e| AmlgraphError::from_io(path_ref.display().to_string(), e))?;
    let mut reader = BufReader::with_capacity(8 * 1024, file);
    let mut header_line = String::new();
    let n = reader
        .read_line(&mut header_line)
        .map_err(|e| AmlgraphError::from_io(path_ref.display().to_string(), e))?;
    if n == 0 {
        return Err(AmlgraphError::EmptyInput {
            context: path_ref.display().to_string(),
        });
    }
    parse_csv_line(&header_line, 1)
}

/// Formats a string as an RFC-4180 CSV field, quoting and escaping only when required.
pub fn format_csv_field(field: &str) -> String {
    let needs_quotes = field.contains([',', '"', '\n', '\r']);
    if !needs_quotes {
        return field.to_string();
    }
    let mut out = String::with_capacity(field.len() + 2);
    out.push('"');
    for ch in field.chars() {
        if ch == '"' {
            out.push('"');
        }
        out.push(ch);
    }
    out.push('"');
    out
}

/// In-memory tabular CSV representation loaded with zero external dependencies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Column header names from line 1.
    pub headers: Vec<String>,
    /// Parsed data rows.
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Reads an entire CSV table from any buffered reader.
    pub fn from_reader<R: BufRead>(mut reader: R) -> Result<Self> {
        let mut ws = CsvLineWorkspace::new();
        if !ws.next_raw_line(&mut reader, "CsvTable::from_reader")? {
            return Err(AmlgraphError::EmptyInput {
                context: "CsvTable::from_reader".to_string(),
            });
        }
        let h_count = ws.parse_current_line(1)?;
        let mut headers = Vec::with_capacity(h_count);
        for i in 0..h_count {
            headers.push(ws.field(i).unwrap_or("").to_string());
        }

        let mut rows = Vec::new();
        let mut line_num = 1_usize;
        while ws.next_raw_line(&mut reader, "CsvTable::from_reader")? {
            line_num += 1;
            if ws.is_blank() {
                continue;
            }
            let f_count = ws.parse_current_line(line_num)?;
            let mut record = Vec::with_capacity(f_count);
            for i in 0..f_count {
                record.push(ws.field(i).unwrap_or("").to_string());
            }
            rows.push(record);
        }
        Ok(Self { headers, rows })
    }

    /// Reads an entire CSV table from a filesystem path.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .map_err(|e| AmlgraphError::from_io(path_ref.display().to_string(), e))?;
        Self::from_reader(BufReader::with_capacity(IO_BUF_CAPACITY, file))
    }

    /// Returns the 0-based column index for `name`, if present.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h.trim() == name)
    }
}

/// Streams a single named numeric (`f64`) column from a CSV file without materializing other columns.
///
/// Blank cells are skipped unless `strict` is `true`. Non-numeric non-empty cells always return
/// [`AmlgraphError::ParseError`].
pub fn read_numeric_column<P: AsRef<Path>>(
    path: P,
    column_name: &str,
    strict: bool,
) -> Result<Vec<f64>> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref)
        .map_err(|e| AmlgraphError::from_io(path_ref.display().to_string(), e))?;
    read_numeric_column_from_reader(
        BufReader::with_capacity(IO_BUF_CAPACITY, file),
        column_name,
        strict,
    )
}

/// Streams a single named numeric (`f64`) column from any [`BufRead`] source with zero per-row allocations.
pub fn read_numeric_column_from_reader<R: BufRead>(
    mut reader: R,
    column_name: &str,
    strict: bool,
) -> Result<Vec<f64>> {
    let mut ws = CsvLineWorkspace::new();
    if !ws.next_raw_line(&mut reader, "read_numeric_column")? {
        return Err(AmlgraphError::EmptyInput {
            context: "read_numeric_column".to_string(),
        });
    }
    let h_count = ws.parse_current_line(1)?;
    let mut col_idx = None;
    for i in 0..h_count {
        if ws.field(i).unwrap_or("").trim() == column_name {
            col_idx = Some(i);
            break;
        }
    }
    let col_idx = col_idx.ok_or_else(|| {
        AmlgraphError::invalid_param(
            "column_name",
            format!("column `{column_name}` not found in CSV header"),
        )
    })?;

    let mut values = Vec::new();
    let mut line_num = 1_usize;
    while ws.next_raw_line(&mut reader, "read_numeric_column")? {
        line_num += 1;
        if ws.is_blank() {
            continue;
        }
        let _ = ws.parse_current_line(line_num)?;
        let raw = ws.field(col_idx).unwrap_or("").trim();
        if raw.is_empty() {
            if strict {
                return Err(AmlgraphError::ParseError {
                    line: line_num,
                    message: format!("empty value in column `{column_name}`"),
                });
            }
            continue;
        }
        let parsed = raw.parse::<f64>().map_err(|_| AmlgraphError::ParseError {
            line: line_num,
            message: format!("failed to parse `{raw}` as f64 in column `{column_name}`"),
        })?;
        values.push(parsed);
    }
    Ok(values)
}

/// Parses an integer Unix timestamp or calendar date (`YYYY-MM-DD` or `MM/DD/YYYY`) into Unix epoch seconds.
pub fn parse_timestamp_or_date(raw: &str, line_num: usize) -> Result<i64> {
    let trimmed = raw.trim();
    let bytes = trimmed.as_bytes();
    if let Some(ts) = fast_parse_ascii_i64(bytes) {
        return Ok(ts);
    }
    if let Some((y, m, d)) = parse_ymd(trimmed) {
        return civil_to_unix_seconds(y, m, d, line_num);
    }
    if let Some((m, d, y)) = parse_mdy(trimmed) {
        return civil_to_unix_seconds(y, m, d, line_num);
    }
    Err(AmlgraphError::ParseError {
        line: line_num,
        message: format!("cannot parse `{trimmed}` as i64 timestamp, YYYY-MM-DD, or MM/DD/YYYY"),
    })
}

#[inline]
fn fast_parse_ascii_i64(bytes: &[u8]) -> Option<i64> {
    if bytes.is_empty() {
        return None;
    }
    let (neg, digits) = match bytes[0] {
        b'-' => (true, &bytes[1..]),
        b'+' => (false, &bytes[1..]),
        _ => (false, bytes),
    };
    if digits.is_empty() || digits.len() > 18 {
        return if digits.len() > 18 {
            std::str::from_utf8(bytes).ok()?.parse::<i64>().ok()
        } else {
            None
        };
    }
    let mut acc = 0_i64;
    for &b in digits {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc * 10 + i64::from(b - b'0');
    }
    Some(if neg { -acc } else { acc })
}

fn parse_ymd(s: &str) -> Option<(i64, u32, u32)> {
    let mut parts = s.split('-');
    let y = parts.next()?.parse::<i64>().ok()?;
    let m = parts.next()?.parse::<u32>().ok()?;
    let d_raw = parts.next()?;
    let d_part = d_raw.split(['T', ' ']).next()?;
    let d = d_part.parse::<u32>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((y, m, d))
}

fn parse_mdy(s: &str) -> Option<(u32, u32, i64)> {
    let mut parts = s.split('/');
    let m = parts.next()?.parse::<u32>().ok()?;
    let d = parts.next()?.parse::<u32>().ok()?;
    let y_raw = parts.next()?;
    let y_part = y_raw.split(['T', ' ']).next()?;
    let y = y_part.parse::<i64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((m, d, y))
}

/// Howard Hinnant's exact civil-date to Unix days conversion (`1970-01-01` = 0),
/// with exact Gregorian calendar days-in-month validation.
fn civil_to_unix_seconds(year: i64, month: u32, day: u32, line_num: usize) -> Result<i64> {
    if !(1..=12).contains(&month) {
        return Err(AmlgraphError::ParseError {
            line: line_num,
            message: format!("invalid calendar date {year:04}-{month:02}-{day:02}"),
        });
    }
    let is_leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap {
                29
            } else {
                28
            }
        }
        _ => 0,
    };
    if day == 0 || day > max_day {
        return Err(AmlgraphError::ParseError {
            line: line_num,
            message: format!("invalid calendar date {year:04}-{month:02}-{day:02}"),
        });
    }
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = month as u64;
    let d = day as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + (doe as i64) - 719_468;
    Ok(days * 86_400)
}

/// Streams directed [`TransactionRecord`] rows from a CSV file.
///
/// When `timestamp_col` is `None`, assigns sequential 0-based row indices as monotonic ledger ticks.
/// Rows with empty source/destination or blank/non-positive amounts are skipped when `strict` is `false`.
pub fn read_transactions_csv<P: AsRef<Path>>(
    path: P,
    src_col: &str,
    dst_col: &str,
    amount_col: &str,
    timestamp_col: Option<&str>,
    strict: bool,
) -> Result<Vec<TransactionRecord>> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref)
        .map_err(|e| AmlgraphError::from_io(path_ref.display().to_string(), e))?;
    read_transactions_from_reader(
        BufReader::with_capacity(IO_BUF_CAPACITY, file),
        src_col,
        dst_col,
        amount_col,
        timestamp_col,
        strict,
    )
}

/// Streams directed [`TransactionRecord`] rows from any [`BufRead`] source.
pub fn read_transactions_from_reader<R: BufRead>(
    mut reader: R,
    src_col: &str,
    dst_col: &str,
    amount_col: &str,
    timestamp_col: Option<&str>,
    strict: bool,
) -> Result<Vec<TransactionRecord>> {
    let mut ws = CsvLineWorkspace::new();
    if !ws.next_raw_line(&mut reader, "read_transactions")? {
        return Err(AmlgraphError::EmptyInput {
            context: "read_transactions".to_string(),
        });
    }
    let h_count = ws.parse_current_line(1)?;
    let mut headers = Vec::with_capacity(h_count);
    for i in 0..h_count {
        headers.push(ws.field(i).unwrap_or("").trim().to_string());
    }
    let find_col = |name: &str| -> Result<usize> {
        headers.iter().position(|h| h == name).ok_or_else(|| {
            AmlgraphError::invalid_param(
                "column_name",
                format!("column `{name}` not found in CSV header"),
            )
        })
    };
    let src_idx = find_col(src_col)?;
    let dst_idx = find_col(dst_col)?;
    let amt_idx = find_col(amount_col)?;
    let ts_idx = match timestamp_col {
        Some(col) => Some(find_col(col)?),
        None => None,
    };

    let mut records = Vec::new();
    let mut seq_tick = 0_i64;
    let mut line_num = 1_usize;

    while ws.next_raw_line(&mut reader, "read_transactions")? {
        line_num += 1;
        if ws.is_blank() {
            continue;
        }
        let _ = ws.parse_current_line(line_num)?;
        let src = ws.field(src_idx).unwrap_or("").trim();
        let dst = ws.field(dst_idx).unwrap_or("").trim();
        let amt_raw = ws.field(amt_idx).unwrap_or("").trim();

        if src.is_empty() || dst.is_empty() || amt_raw.is_empty() {
            if strict {
                return Err(AmlgraphError::ParseError {
                    line: line_num,
                    message: "missing required src, dst, or amount field".to_string(),
                });
            }
            continue;
        }

        let amount = amt_raw
            .parse::<f64>()
            .map_err(|_| AmlgraphError::ParseError {
                line: line_num,
                message: format!("failed to parse `{amt_raw}` as f64 in column `{amount_col}`"),
            })?;
        if !amount.is_finite() || amount <= 0.0 {
            if strict {
                return Err(AmlgraphError::invalid_param(
                    "amount",
                    format!(
                        "line {line_num}: transaction amount must be finite and strictly positive"
                    ),
                ));
            }
            continue;
        }

        let timestamp = match ts_idx {
            Some(ti) => {
                let raw_ts = ws.field(ti).unwrap_or("").trim();
                if raw_ts.is_empty() {
                    if strict {
                        return Err(AmlgraphError::ParseError {
                            line: line_num,
                            message: "empty timestamp field".to_string(),
                        });
                    }
                    seq_tick
                } else {
                    parse_timestamp_or_date(raw_ts, line_num)?
                }
            }
            None => seq_tick,
        };
        seq_tick += 1;

        records.push(TransactionRecord {
            src_account: src.to_string(),
            dst_account: dst.to_string(),
            amount,
            timestamp,
        });
    }
    Ok(records)
}

/// Streams a CSV file directly into a compiled [`TransactionGraph`] without materializing
/// intermediate [`TransactionRecord`] strings on the heap.
pub fn read_transaction_graph_csv<P: AsRef<Path>>(
    path: P,
    src_col: &str,
    dst_col: &str,
    amount_col: &str,
    timestamp_col: Option<&str>,
    strict: bool,
    options: GraphBuildOptions,
) -> Result<TransactionGraph> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref)
        .map_err(|e| AmlgraphError::from_io(path_ref.display().to_string(), e))?;
    let approx_edges = file
        .metadata()
        .ok()
        .map(|m| (m.len() as usize) / 32)
        .unwrap_or(1024);
    read_transaction_graph_from_reader_with_hint(
        BufReader::with_capacity(IO_BUF_CAPACITY, file),
        src_col,
        dst_col,
        amount_col,
        timestamp_col,
        strict,
        options,
        approx_edges,
    )
}

/// Streams any [`BufRead`] source directly into a compiled [`TransactionGraph`].
pub fn read_transaction_graph_from_reader<R: BufRead>(
    reader: R,
    src_col: &str,
    dst_col: &str,
    amount_col: &str,
    timestamp_col: Option<&str>,
    strict: bool,
    options: GraphBuildOptions,
) -> Result<TransactionGraph> {
    read_transaction_graph_from_reader_with_hint(
        reader,
        src_col,
        dst_col,
        amount_col,
        timestamp_col,
        strict,
        options,
        1024,
    )
}

#[allow(clippy::too_many_arguments)]
fn read_transaction_graph_from_reader_with_hint<R: BufRead>(
    mut reader: R,
    src_col: &str,
    dst_col: &str,
    amount_col: &str,
    timestamp_col: Option<&str>,
    strict: bool,
    options: GraphBuildOptions,
    edge_hint: usize,
) -> Result<TransactionGraph> {
    let mut ws = CsvLineWorkspace::new();
    if !ws.next_raw_line(&mut reader, "read_transaction_graph")? {
        return Err(AmlgraphError::EmptyInput {
            context: "read_transaction_graph".to_string(),
        });
    }
    let h_count = ws.parse_current_line(1)?;
    let mut headers = Vec::with_capacity(h_count);
    for i in 0..h_count {
        headers.push(ws.field(i).unwrap_or("").trim().to_string());
    }
    let find_col = |name: &str| -> Result<usize> {
        headers.iter().position(|h| h == name).ok_or_else(|| {
            AmlgraphError::invalid_param(
                "column_name",
                format!("column `{name}` not found in CSV header"),
            )
        })
    };
    let src_idx = find_col(src_col)?;
    let dst_idx = find_col(dst_col)?;
    let amt_idx = find_col(amount_col)?;
    let ts_idx = match timestamp_col {
        Some(col) => Some(find_col(col)?),
        None => None,
    };

    let vertex_hint = (edge_hint / 4).max(64);
    let mut builder = TransactionGraphBuilder::with_capacity(vertex_hint, edge_hint, options);
    let mut seq_tick = 0_i64;
    let mut line_num = 1_usize;

    while ws.next_raw_line(&mut reader, "read_transaction_graph")? {
        line_num += 1;
        if ws.is_blank() {
            continue;
        }
        let _ = ws.parse_current_line(line_num)?;
        let src = ws.field(src_idx).unwrap_or("").trim();
        let dst = ws.field(dst_idx).unwrap_or("").trim();
        let amt_raw = ws.field(amt_idx).unwrap_or("").trim();

        if src.is_empty() || dst.is_empty() || amt_raw.is_empty() {
            if strict {
                return Err(AmlgraphError::ParseError {
                    line: line_num,
                    message: "missing required src, dst, or amount field".to_string(),
                });
            }
            continue;
        }

        let amount = amt_raw
            .parse::<f64>()
            .map_err(|_| AmlgraphError::ParseError {
                line: line_num,
                message: format!("failed to parse `{amt_raw}` as f64 in column `{amount_col}`"),
            })?;
        if !amount.is_finite() || amount <= 0.0 {
            if strict {
                return Err(AmlgraphError::invalid_param(
                    "amount",
                    format!(
                        "line {line_num}: transaction amount must be finite and strictly positive"
                    ),
                ));
            }
            continue;
        }

        let timestamp = match ts_idx {
            Some(ti) => {
                let raw_ts = ws.field(ti).unwrap_or("").trim();
                if raw_ts.is_empty() {
                    if strict {
                        return Err(AmlgraphError::ParseError {
                            line: line_num,
                            message: "empty timestamp field".to_string(),
                        });
                    }
                    seq_tick
                } else {
                    parse_timestamp_or_date(raw_ts, line_num)?
                }
            }
            None => seq_tick,
        };
        seq_tick += 1;

        let _ = builder.add_transaction(src, dst, amount, timestamp)?;
    }

    builder.build()
}

/// Streams a CMS Open Payments CSV extract into both the raw positive `amount_usd` vector and
/// a synthesized payer-to-recipient [`TransactionGraph`] (`mfg_<id> -> rec_<profile|hosp|entity>`).
pub fn read_cms_open_payments_csv<P: AsRef<Path>>(
    path: P,
    options: GraphBuildOptions,
) -> Result<(Vec<f64>, TransactionGraph)> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref)
        .map_err(|e| AmlgraphError::from_io(path_ref.display().to_string(), e))?;
    let mut reader = BufReader::with_capacity(IO_BUF_CAPACITY, file);
    let mut ws = CsvLineWorkspace::new();
    if !ws.next_raw_line(&mut reader, "read_cms_open_payments_csv")? {
        return Err(AmlgraphError::EmptyInput {
            context: "read_cms_open_payments_csv".to_string(),
        });
    }
    let h_count = ws.parse_current_line(1)?;
    let mut headers = Vec::with_capacity(h_count);
    for i in 0..h_count {
        headers.push(ws.field(i).unwrap_or("").trim().to_string());
    }
    let find_opt = |name: &str| -> Option<usize> { headers.iter().position(|h| h == name) };

    let mfg_idx = find_opt("manufacturer_id").ok_or_else(|| {
        AmlgraphError::invalid_param("manufacturer_id", "missing `manufacturer_id` column")
    })?;
    let amt_idx = find_opt("amount_usd")
        .ok_or_else(|| AmlgraphError::invalid_param("amount_usd", "missing `amount_usd` column"))?;
    let prof_idx = find_opt("covered_recipient_profile_id");
    let hosp_idx = find_opt("teaching_hospital_id");
    let ent_idx = find_opt("noncovered_recipient_entity_name");
    let rec_id_idx = find_opt("record_id");
    let date_idx = find_opt("date_of_payment");

    let mut amounts = Vec::with_capacity(20_000);
    let mut builder = TransactionGraphBuilder::with_capacity(2_048, 20_000, options);
    let mut src_label = String::with_capacity(32);
    let mut dst_label = String::with_capacity(64);
    let mut seq_tick = 0_i64;
    let mut line_num = 1_usize;

    while ws.next_raw_line(&mut reader, "read_cms_open_payments_csv")? {
        line_num += 1;
        if ws.is_blank() {
            continue;
        }
        let _ = ws.parse_current_line(line_num)?;
        let amt_raw = ws.field(amt_idx).unwrap_or("").trim();
        if amt_raw.is_empty() {
            continue;
        }
        let amount = amt_raw
            .parse::<f64>()
            .map_err(|_| AmlgraphError::ParseError {
                line: line_num,
                message: format!("failed to parse `{amt_raw}` as f64 in `amount_usd`"),
            })?;
        if !amount.is_finite() || amount <= 0.0 {
            continue;
        }
        amounts.push(amount);

        let mfg = ws.field(mfg_idx).unwrap_or("").trim();
        if mfg.is_empty() {
            continue;
        }
        src_label.clear();
        src_label.push_str("mfg_");
        src_label.push_str(mfg);

        dst_label.clear();
        let prof = prof_idx.and_then(|i| ws.field(i)).unwrap_or("").trim();
        let hosp = hosp_idx.and_then(|i| ws.field(i)).unwrap_or("").trim();
        let ent = ent_idx.and_then(|i| ws.field(i)).unwrap_or("").trim();
        let rec_fallback = rec_id_idx.and_then(|i| ws.field(i)).unwrap_or("").trim();

        if !prof.is_empty() {
            dst_label.push_str("prof_");
            dst_label.push_str(prof);
        } else if !hosp.is_empty() {
            dst_label.push_str("hosp_");
            dst_label.push_str(hosp);
        } else if !ent.is_empty() {
            dst_label.push_str("ent_");
            dst_label.push_str(ent);
        } else if !rec_fallback.is_empty() {
            dst_label.push_str("rec_");
            dst_label.push_str(rec_fallback);
        } else {
            let _ = write!(dst_label, "row_{line_num}");
        }

        let timestamp = match date_idx {
            Some(di) => {
                let raw_ts = ws.field(di).unwrap_or("").trim();
                if raw_ts.is_empty() {
                    seq_tick
                } else {
                    parse_timestamp_or_date(raw_ts, line_num)?
                }
            }
            None => seq_tick,
        };
        seq_tick += 1;

        let _ = builder.add_transaction(&src_label, &dst_label, amount, timestamp)?;
    }

    Ok((amounts, builder.build()?))
}

/// Streams selected numeric columns from a CSV file into a dense [`FeatureMatrix`].
///
/// When `strict` is `false`, rows containing blank or non-finite values in any selected column are skipped.
pub fn read_feature_matrix_csv<P: AsRef<Path>>(
    path: P,
    columns: &[&str],
    strict: bool,
) -> Result<FeatureMatrix> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref)
        .map_err(|e| AmlgraphError::from_io(path_ref.display().to_string(), e))?;
    read_feature_matrix_from_reader(
        BufReader::with_capacity(IO_BUF_CAPACITY, file),
        columns,
        strict,
    )
}

/// Streams selected numeric columns from any [`BufRead`] source into a dense [`FeatureMatrix`]
/// with zero per-row heap allocations.
pub fn read_feature_matrix_from_reader<R: BufRead>(
    mut reader: R,
    columns: &[&str],
    strict: bool,
) -> Result<FeatureMatrix> {
    if columns.is_empty() {
        return Err(AmlgraphError::EmptyInput {
            context: "read_feature_matrix columns".to_string(),
        });
    }
    let mut ws = CsvLineWorkspace::new();
    if !ws.next_raw_line(&mut reader, "read_feature_matrix")? {
        return Err(AmlgraphError::EmptyInput {
            context: "read_feature_matrix".to_string(),
        });
    }
    let h_count = ws.parse_current_line(1)?;
    let mut headers = Vec::with_capacity(h_count);
    for i in 0..h_count {
        headers.push(ws.field(i).unwrap_or("").trim().to_string());
    }

    let mut col_indices = Vec::with_capacity(columns.len());
    for &col in columns {
        let idx = headers.iter().position(|h| h == col).ok_or_else(|| {
            AmlgraphError::invalid_param(
                "columns",
                format!("column `{col}` not found in CSV header"),
            )
        })?;
        col_indices.push(idx);
    }

    let num_cols = col_indices.len();
    let mut data = Vec::new();
    let mut num_rows = 0_usize;
    let mut row_buf = vec![0.0_f64; num_cols];
    let mut line_num = 1_usize;

    while ws.next_raw_line(&mut reader, "read_feature_matrix")? {
        line_num += 1;
        if ws.is_blank() {
            continue;
        }
        let _ = ws.parse_current_line(line_num)?;
        let mut valid_row = true;
        for (j, &ci) in col_indices.iter().enumerate() {
            let raw = ws.field(ci).unwrap_or("").trim();
            if raw.is_empty() {
                if strict {
                    return Err(AmlgraphError::ParseError {
                        line: line_num,
                        message: format!("empty value in column `{}`", columns[j]),
                    });
                }
                valid_row = false;
                break;
            }
            let parsed = raw.parse::<f64>().map_err(|_| AmlgraphError::ParseError {
                line: line_num,
                message: format!("failed to parse `{raw}` as f64 in column `{}`", columns[j]),
            })?;
            if !parsed.is_finite() {
                if strict {
                    return Err(AmlgraphError::non_finite(format!(
                        "line {line_num} column `{}`",
                        columns[j]
                    )));
                }
                valid_row = false;
                break;
            }
            row_buf[j] = parsed;
        }
        if valid_row {
            data.extend_from_slice(&row_buf);
            num_rows += 1;
        }
    }

    FeatureMatrix::new(
        data,
        num_rows,
        num_cols,
        columns.iter().map(|s| (*s).to_string()).collect(),
    )
}

/// Writes a [`JsonValue`] to a filesystem path, creating parent directories if needed.
pub fn write_json_file<P: AsRef<Path>>(path: P, value: &JsonValue, indent: usize) -> Result<()> {
    let path_ref = path.as_ref();
    if let Some(parent) = path_ref.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent)
                .map_err(|e| AmlgraphError::from_io(parent.display().to_string(), e))?;
        }
    }
    let rendered = value.to_pretty_string(indent)?;
    let file = File::create(path_ref)
        .map_err(|e| AmlgraphError::from_io(path_ref.display().to_string(), e))?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    writer
        .write_all(rendered.as_bytes())
        .and_then(|()| writer.write_all(b"\n"))
        .and_then(|()| writer.flush())
        .map_err(|e| AmlgraphError::from_io(path_ref.display().to_string(), e))
}

/// Order-preserving, zero-dependency JSON value tree for deterministic CLI output.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// Unsigned 64-bit integer.
    UInt(u64),
    /// Finite IEEE-754 `f64`.
    Float(f64),
    /// UTF-8 JSON string.
    Str(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Insertion-ordered JSON object.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Serializes this value into compact RFC-8259 JSON.
    pub fn to_compact_string(&self) -> Result<String> {
        let mut out = String::new();
        self.write_json(&mut out, None, 0)?;
        Ok(out)
    }

    /// Serializes this value into pretty-printed RFC-8259 JSON with `indent` spaces per level.
    pub fn to_pretty_string(&self, indent: usize) -> Result<String> {
        let mut out = String::new();
        self.write_json(&mut out, Some(indent), 0)?;
        Ok(out)
    }

    fn write_json(&self, out: &mut String, indent: Option<usize>, depth: usize) -> Result<()> {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(n) => {
                let _ = write!(out, "{n}");
            }
            Self::UInt(n) => {
                let _ = write!(out, "{n}");
            }
            Self::Float(v) => {
                if !v.is_finite() {
                    return Err(AmlgraphError::non_finite("JsonValue::Float"));
                }
                let av = v.abs();
                if av == 0.0 {
                    out.push_str("0.0");
                } else if !(1.0e-6..1.0e15).contains(&av) {
                    let _ = write!(out, "{v:e}");
                } else {
                    let _ = write!(out, "{v}");
                }
            }
            Self::Str(s) => write_escaped_json_string(out, s),
            Self::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return Ok(());
                }
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    if let Some(sp) = indent {
                        out.push('\n');
                        push_spaces(out, (depth + 1) * sp);
                    }
                    item.write_json(out, indent, depth + 1)?;
                }
                if let Some(sp) = indent {
                    out.push('\n');
                    push_spaces(out, depth * sp);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return Ok(());
                }
                out.push('{');
                for (idx, (k, v)) in entries.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    if let Some(sp) = indent {
                        out.push('\n');
                        push_spaces(out, (depth + 1) * sp);
                    }
                    write_escaped_json_string(out, k);
                    if indent.is_some() {
                        out.push_str(": ");
                    } else {
                        out.push(':');
                    }
                    v.write_json(out, indent, depth + 1)?;
                }
                if let Some(sp) = indent {
                    out.push('\n');
                    push_spaces(out, depth * sp);
                }
                out.push('}');
            }
        }
        Ok(())
    }
}

fn push_spaces(out: &mut String, count: usize) {
    const SPACES: &str = "                                                                ";
    let mut rem = count;
    while rem >= SPACES.len() {
        out.push_str(SPACES);
        rem -= SPACES.len();
    }
    if rem > 0 {
        out.push_str(&SPACES[..rem]);
    }
}

fn write_escaped_json_string(out: &mut String, s: &str) {
    out.push('"');
    if !s.bytes().any(|b| b < 0x20 || b == b'"' || b == b'\\') {
        out.push_str(s);
        out.push('"');
        return;
    }
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
