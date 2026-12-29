#!/usr/bin/env Rscript
# Independent R 4.6.2 reference oracle and benchmark for amlgraph-rs.
#
# Uses ONLY installed packages (zero install.packages() calls):
#   base, stats, utils, methods, data.table, Matrix
#
# Implements exact references matching docs/MATH_SPEC.md and benchmarks/bench_python.py:
#   1. Benford's Law suite (D1, D2, D12 chi2/G/MAD/Z/p-values + Mantissa Arc Test)
#   2. Exact O(V+E) fan-in / fan-out structuring (smurfing near $10k CTR threshold)
#   3. Bounded-length elementary topological cycles (Matrix algebra, L=2..4),
#      temporal flow-preserving cycles (data.table non-equi joins, parity),
#      and pass-through layering chains (data.table non-equi joins, hops=3..6)
#   4. Sparse power-iteration PageRank & Personalized PageRank (Matrix dgCMatrix)
#   5. 16-feature AML account matrix (Weber et al. 2019) + Liu-Ting-Zhou (2008)
#      Isolation Forest (200 trees, psi=256, max_depth=8) in pure base R
#
# Writes valid JSON to benchmarks/r_results.json matching the exact metric keys
# of benchmarks/python_results.json inside parity_metrics.

suppressPackageStartupMessages({
  library(data.table)
  library(Matrix)
})

# ---------------------------------------------------------------------------
# Constants (matching docs/MATH_SPEC.md & benchmarks/bench_python.py)
# ---------------------------------------------------------------------------

EULER_GAMMA <- 0.577215664901532860606512090082402431
EXACT_POW10 <- 10.0^(0:22)

bst_c <- function(n) {
  if (n <= 1.0) return(0.0)
  if (n == 2.0) return(1.0)
  2.0 * (log(n - 1.0) + EULER_GAMMA) - (2.0 * (n - 1.0) / n)
}

# ---------------------------------------------------------------------------
# Path & Metadata Helpers
# ---------------------------------------------------------------------------

resolve_repo_root <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_path <- normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = TRUE)
    return(dirname(dirname(script_path)))
  }
  if (file.exists("benchmarks/data/parity.csv")) {
    return(normalizePath(".", mustWork = TRUE))
  }
  if (file.exists("data/parity.csv")) {
    return(normalizePath("..", mustWork = TRUE))
  }
  normalizePath(".", mustWork = TRUE)
}

read_metadata_seeds <- function(meta_path, section_name, fallback) {
  if (!file.exists(meta_path)) return(fallback)
  txt <- paste(readLines(meta_path, warn = FALSE), collapse = "\n")
  sec_pos <- regexpr(sprintf('"%s"\\s*:\\s*\\{', section_name), txt, perl = TRUE)
  if (sec_pos < 0L) return(fallback)
  sub_txt <- substring(txt, sec_pos)
  m <- regexpr('"canonical_ppr_seeds"\\s*:\\s*"([^"]+)"', sub_txt, perl = TRUE)
  if (m < 0L) return(fallback)
  c_start <- attr(m, "capture.start")[1L]
  c_len <- attr(m, "capture.length")[1L]
  if (c_start < 0L || c_len <= 0L) return(fallback)
  substr(sub_txt, c_start, c_start + c_len - 1L)
}

elapsed_ms_since <- function(t0) {
  (proc.time()[["elapsed"]] - t0) * 1000.0
}

# ---------------------------------------------------------------------------
# Compensated Summation (Neumaier 1974) for Short Vectors
# ---------------------------------------------------------------------------

neumaier_sum <- function(x) {
  s <- 0.0
  c_comp <- 0.0
  for (v in x) {
    t_val <- s + v
    if (abs(s) >= abs(v)) {
      c_comp <- c_comp + ((s - t_val) + v)
    } else {
      c_comp <- c_comp + ((v - t_val) + s)
    }
    s <- t_val
  }
  s + c_comp
}

# ---------------------------------------------------------------------------
# Zero-Dependency Base-R JSON Serializer
# ---------------------------------------------------------------------------

json_array <- function(x) {
  class(x) <- c("amlgraph_json_array", class(x))
  x
}

json_escape_string <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  # Escape any remaining ASCII control characters (0x01..0x1f) as \uXXXX.
  if (grepl("[\\x01-\\x1f]", s, perl = TRUE)) {
    codepoints <- utf8ToInt(enc2utf8(s))
    parts <- vapply(codepoints, function(cp) {
      if (cp < 32L) sprintf("\\u%04x", cp) else intToUtf8(cp)
    }, character(1L), USE.NAMES = FALSE)
    s <- paste0(parts, collapse = "")
  }
  paste0("\"", s, "\"")
}

json_fmt_num <- function(x) {
  if (!is.finite(x)) return("null")
  if (x == 0.0) x <- 0.0
  sprintf("%.17g", x)
}

json_fmt_int <- function(x) {
  if (is.na(x)) return("null")
  if (is.double(x)) {
    if (!is.finite(x)) return("null")
    return(sprintf("%.0f", x))
  }
  sprintf("%d", as.integer(x))
}

json_fmt_vec <- function(x) {
  n <- length(x)
  if (n == 0L) return("[]")
  if (is.character(x)) {
    out <- rep("null", n)
    ok <- !is.na(x)
    if (any(ok)) {
      out[ok] <- vapply(x[ok], json_escape_string, character(1L), USE.NAMES = FALSE)
    }
    return(paste0("[", paste0(out, collapse = ","), "]"))
  }
  if (is.logical(x)) {
    out <- ifelse(is.na(x), "null", ifelse(x, "true", "false"))
    return(paste0("[", paste0(out, collapse = ","), "]"))
  }
  if (is.integer(x)) {
    out <- ifelse(is.na(x), "null", sprintf("%d", x))
    return(paste0("[", paste0(out, collapse = ","), "]"))
  }
  if (is.double(x)) {
    x_clean <- x
    x_clean[is.finite(x_clean) & (x_clean == 0.0)] <- 0.0
    out <- ifelse(!is.finite(x_clean), "null", sprintf("%.17g", x_clean))
    return(paste0("[", paste0(out, collapse = ","), "]"))
  }
  stop(sprintf("Unsupported atomic vector type in JSON serializer: %s", typeof(x)))
}

to_json <- function(x) {
  if (is.null(x)) return("null")

  is_arr <- inherits(x, "amlgraph_json_array")
  if (is_arr) {
    x <- unclass(x)
    if (is.list(x)) {
      if (length(x) == 0L) return("[]")
      elems <- vapply(x, to_json, character(1L), USE.NAMES = FALSE)
      return(paste0("[", paste0(elems, collapse = ","), "]"))
    }
    return(json_fmt_vec(x))
  }

  if (is.list(x)) {
    n <- length(x)
    nms <- names(x)
    if (is.null(nms)) {
      if (n == 0L) return("[]")
      elems <- vapply(x, to_json, character(1L), USE.NAMES = FALSE)
      return(paste0("[", paste0(elems, collapse = ","), "]"))
    }
    if (n == 0L) return("{}")
    keys <- vapply(nms, json_escape_string, character(1L), USE.NAMES = FALSE)
    vals <- vapply(x, to_json, character(1L), USE.NAMES = FALSE)
    return(paste0("{", paste0(keys, ":", vals, collapse = ","), "}"))
  }

  if (length(x) != 1L) {
    return(json_fmt_vec(x))
  }

  if (is.logical(x)) {
    if (is.na(x)) return("null")
    return(if (x) "true" else "false")
  }
  if (is.integer(x)) {
    return(json_fmt_int(x))
  }
  if (is.double(x)) {
    return(json_fmt_num(x))
  }
  if (is.character(x)) {
    if (is.na(x)) return("null")
    return(json_escape_string(x))
  }

  stop(sprintf("Unsupported object type in JSON serializer: %s", typeof(x)))
}

# ---------------------------------------------------------------------------
# 1. Benford's Law Forensic Suite (Nigrini 2012)
# ---------------------------------------------------------------------------

classify_mad <- function(kind, mad_val) {
  if (kind == "D1") {
    close_max <- 0.0060
    accept_max <- 0.0120
    marginal_max <- 0.0150
  } else if (kind == "D2") {
    close_max <- 0.0080
    accept_max <- 0.0100
    marginal_max <- 0.0120
  } else {
    close_max <- 0.0012
    accept_max <- 0.0018
    marginal_max <- 0.0022
  }
  if (mad_val <= close_max) return("Close conformity")
  if (mad_val <= accept_max) return("Acceptable conformity")
  if (mad_val <= marginal_max) return("Marginally acceptable conformity")
  "Nonconformity"
}

extract_d12 <- function(x, l10) {
  n <- length(x)
  out <- integer(n)
  in_range <- (x >= 1.0e-290) & (x < 1.0e290)
  expon <- floor(l10)
  abs_expon <- abs(expon)

  scale <- numeric(n)
  small_pos <- in_range & (abs_expon < 23) & (expon >= 0)
  small_neg <- in_range & (abs_expon < 23) & (expon < 0)
  big_pos <- in_range & (abs_expon >= 23) & (expon >= 0)
  big_neg <- in_range & (abs_expon >= 23) & (expon < 0)

  if (any(small_pos)) {
    scale[small_pos] <- x[small_pos] / EXACT_POW10[as.integer(expon[small_pos]) + 1L]
  }
  if (any(small_neg)) {
    scale[small_neg] <- x[small_neg] * EXACT_POW10[as.integer(-expon[small_neg]) + 1L]
  }
  if (any(big_pos)) {
    scale[big_pos] <- x[big_pos] / (10.0^expon[big_pos])
  }
  if (any(big_neg)) {
    scale[big_neg] <- x[big_neg] * (10.0^(-expon[big_neg]))
  }

  s10 <- numeric(n)
  s10[in_range] <- scale[in_range] * 10.0
  floored <- floor(s10)
  frac <- s10 - floored
  fast_ok <- in_range &
    (s10 >= 10.00000001) &
    (s10 < 99.99999999) &
    (frac > 1.0e-8) &
    (frac < 1.0 - 1.0e-8)
  out[fast_ok] <- as.integer(floored[fast_ok])

  bad_idx <- which(!fast_ok)
  if (length(bad_idx) > 0L) {
    fmt <- sprintf("%.11e", x[bad_idx])
    d1_b <- as.integer(substr(fmt, 1L, 1L))
    d2_b <- as.integer(substr(fmt, 3L, 3L))
    out[bad_idx] <- d1_b * 10L + d2_b
  }
  out
}

build_benford_test <- function(kind, digits_seq, counts, expected_probs, n_valid, include_all_digits) {
  k <- length(counts)
  nf <- as.numeric(n_valid)
  obs_f <- as.numeric(counts)
  expected_counts <- nf * expected_probs
  obs_props <- obs_f / nf
  deviations <- obs_props - expected_probs
  diff_cnt <- obs_f - expected_counts

  chi2_stat <- max(0.0, neumaier_sum((diff_cnt * diff_cnt) / expected_counts))
  df <- as.integer(k - 1L)
  chi2_pvalue <- stats::pchisq(chi2_stat, df = df, lower.tail = FALSE)

  pos_mask <- counts > 0L
  g_terms <- obs_f[pos_mask] * log(obs_f[pos_mask] / expected_counts[pos_mask])
  g_stat <- max(0.0, 2.0 * neumaier_sum(g_terms))
  g_pvalue <- stats::pchisq(g_stat, df = df, lower.tail = FALSE)

  mad_val <- neumaier_sum(abs(deviations)) / as.numeric(k)
  conformity <- classify_mad(kind, mad_val)

  continuity <- 0.5 / nf
  abs_dev <- abs(deviations)
  se <- sqrt(expected_probs * (1.0 - expected_probs) / nf)
  z_stats <- numeric(k)
  z_above <- abs_dev > continuity
  if (any(z_above)) {
    z_stats[z_above] <- (abs_dev[z_above] - continuity) / se[z_above]
  }
  z_pvals <- 2.0 * stats::pnorm(z_stats, lower.tail = FALSE)

  digit_rows <- lapply(seq_len(k), function(i) {
    list(
      digit = as.integer(digits_seq[i]),
      observed_count = as.integer(counts[i]),
      expected_count = expected_counts[i],
      observed_prop = obs_props[i],
      expected_prop = expected_probs[i],
      deviation = deviations[i],
      z_statistic = z_stats[i],
      z_pvalue = z_pvals[i]
    )
  })

  res <- list(
    n_valid = as.integer(n_valid),
    degrees_of_freedom = df,
    chi2_stat = chi2_stat,
    chi2_pvalue = chi2_pvalue,
    g_stat = g_stat,
    g_pvalue = g_pvalue,
    mad = mad_val,
    conformity = conformity
  )
  if (include_all_digits) {
    res$digits <- json_array(digit_rows)
  } else {
    ord <- order(-z_stats, digits_seq)
    top_n <- min(5L, k)
    res$top_z_digits <- json_array(digit_rows[ord[seq_len(top_n)]])
  }
  res
}

analyze_benford_suite <- function(raw, use_absolute_value = FALSE, min_value = NULL,
                                  include_all_digits = TRUE) {
  total_input <- length(raw)
  finite_mask <- is.finite(raw)
  excluded_non_finite <- as.integer(total_input - sum(finite_mask))

  x <- raw[finite_mask]
  if (use_absolute_value) x <- abs(x)
  pos_mask <- x > 0.0
  excluded_non_positive <- as.integer(length(x) - sum(pos_mask))
  x <- x[pos_mask]

  if (!is.null(min_value)) {
    min_mask <- x >= min_value
    excluded_below_min <- as.integer(length(x) - sum(min_mask))
    x <- x[min_mask]
  } else {
    excluded_below_min <- 0L
  }

  n_valid <- length(x)
  if (n_valid == 0L) stop("No valid positive finite values for Benford analysis")

  l10 <- log10(x)
  d12 <- extract_d12(x, l10)
  d1 <- d12 %/% 10L
  d2 <- d12 %% 10L

  counts_d1 <- tabulate(d1, nbins = 9L)
  counts_d2 <- tabulate(d2 + 1L, nbins = 10L)
  counts_d12 <- tabulate(d12 - 9L, nbins = 90L)

  seq_d1 <- 1L:9L
  seq_d2 <- 0L:9L
  seq_d12 <- 10L:99L

  probs_d1 <- log10(1.0 + 1.0 / as.numeric(seq_d1))
  probs_d12 <- log10(1.0 + 1.0 / as.numeric(seq_d12))
  probs_d2 <- vapply(seq_d2, function(d) {
    neumaier_sum(log10(1.0 + 1.0 / as.numeric(10L * (1L:9L) + d)))
  }, numeric(1L))

  nf <- as.numeric(n_valid)
  nearest <- round(l10)
  mantissa <- l10 - floor(l10)
  mantissa[abs(l10 - nearest) < 1.0e-14] <- 0.0
  mantissa[mantissa < 0.0 | mantissa >= 1.0] <- 0.0

  angles <- (2.0 * pi) * mantissa
  mean_cos <- sum(cos(angles)) / nf
  mean_sin <- sum(sin(angles)) / nf
  l2_stat <- mean_cos * mean_cos + mean_sin * mean_sin
  rayleigh_pvalue <- min(1.0, max(0.0, exp(-nf * l2_stat)))
  mean_mantissa <- sum(mantissa) / nf
  variance_mantissa <- if (n_valid >= 2L) stats::var(mantissa) else 0.0
  oom <- max(0.0, log10(max(x)) - log10(min(x)))

  list(
    total_input = as.integer(total_input),
    used_count = as.integer(n_valid),
    excluded_non_finite = excluded_non_finite,
    excluded_non_positive = excluded_non_positive,
    excluded_below_min = excluded_below_min,
    first_digit = build_benford_test("D1", seq_d1, counts_d1, probs_d1, n_valid, include_all_digits),
    second_digit = build_benford_test("D2", seq_d2, counts_d2, probs_d2, n_valid, include_all_digits),
    first_two_digits = build_benford_test("D12", seq_d12, counts_d12, probs_d12, n_valid, include_all_digits),
    mantissa_arc = list(
      n_valid = as.integer(n_valid),
      mean_cos = mean_cos,
      mean_sin = mean_sin,
      l2_stat = l2_stat,
      rayleigh_pvalue = rayleigh_pvalue,
      mean_mantissa = mean_mantissa,
      variance_mantissa = variance_mantissa,
      order_of_magnitude = oom
    )
  )
}

# ---------------------------------------------------------------------------
# 2. Graph Construction & Loaders (data.table)
# ---------------------------------------------------------------------------

load_transaction_graph_csv <- function(path) {
  dt <- data.table::fread(
    path,
    select = c("src", "dst", "amount", "timestamp"),
    colClasses = list(character = c("src", "dst"), numeric = c("amount", "timestamp")),
    showProgress = FALSE
  )
  m <- nrow(dt)
  src_chr <- dt$src
  dst_chr <- dt$dst
  amount <- as.numeric(dt$amount)
  ts <- as.numeric(dt$timestamp)

  # Preserve exact Rust/Python account intern order: per row, intern src then dst.
  interleaved <- character(2L * m)
  if (m > 0L) {
    interleaved[seq.int(1L, 2L * m, by = 2L)] <- src_chr
    interleaved[seq.int(2L, 2L * m, by = 2L)] <- dst_chr
  }
  account_ids <- unique(interleaved)
  n <- length(account_ids)

  src_idx <- data.table::chmatch(src_chr, account_ids)
  dst_idx <- data.table::chmatch(dst_chr, account_ids)

  out_counts <- tabulate(src_idx, nbins = n)
  num_dangling <- as.integer(sum(out_counts == 0L))
  num_self_loops <- as.integer(sum(src_idx == dst_idx))

  list(
    num_vertices = as.integer(n),
    num_edges = as.integer(m),
    account_ids = account_ids,
    src_idx = src_idx,
    dst_idx = dst_idx,
    amount = amount,
    ts = ts,
    num_dangling = num_dangling,
    num_self_loops = num_self_loops,
    total_volume = sum(amount),
    min_timestamp = if (m > 0L) min(ts) else NULL,
    max_timestamp = if (m > 0L) max(ts) else NULL
  )
}

graph_summary <- function(g) {
  list(
    num_vertices = g$num_vertices,
    num_edges = g$num_edges,
    num_dangling = g$num_dangling,
    num_self_loops = g$num_self_loops,
    total_volume = g$total_volume,
    min_timestamp = g$min_timestamp,
    max_timestamp = g$max_timestamp
  )
}

parse_seeds <- function(g, seed_spec) {
  if (is.null(seed_spec) || !nzchar(trimws(seed_spec))) {
    return(list(list(vertex_1b = 1L, weight = 1.0)))
  }
  parts <- strsplit(seed_spec, ",", fixed = TRUE)[[1L]]
  seeds <- list()
  for (raw_item in parts) {
    s <- trimws(raw_item)
    if (!nzchar(s)) next
    if (grepl(":", s, fixed = TRUE)) {
      kv <- strsplit(s, ":", fixed = TRUE)[[1L]]
      acct <- trimws(kv[1L])
      w <- as.numeric(trimws(kv[2L]))
    } else {
      acct <- s
      w <- 1.0
    }
    vid <- data.table::chmatch(acct, g$account_ids)
    if (is.na(vid)) stop(sprintf("Seed account not found in graph: %s", acct))
    seeds[[length(seeds) + 1L]] <- list(vertex_1b = as.integer(vid), weight = w)
  }
  seeds
}

# ---------------------------------------------------------------------------
# 3. Exact O(V+E) Fan-In & Fan-Out Structuring Detector
# ---------------------------------------------------------------------------

sweep_structuring_direction <- function(v_vec, cp_vec, b_ts_all, b_amt_all, b_eid_all,
                                        account_ids, n_vertices, ctr_threshold,
                                        min_amount, max_amount, window_seconds,
                                        min_tx_count, min_distinct_cp,
                                        min_aggregate_amount) {
  counts_out <- integer(n_vertices)
  intensity_out <- numeric(n_vertices)
  if (length(v_vec) == 0L) {
    return(list(alerts = json_array(list()), counts = counts_out, intensity = intensity_out))
  }
  v_counts <- tabulate(v_vec, nbins = n_vertices)
  if (!any(v_counts >= min_tx_count)) {
    return(list(alerts = json_array(list()), counts = counts_out, intensity = intensity_out))
  }

  keep <- v_counts[v_vec] >= min_tx_count
  sub_dt <- data.table(
    v = v_vec[keep],
    cp = cp_vec[keep],
    ts = b_ts_all[keep],
    amt = b_amt_all[keep],
    eid = b_eid_all[keep]
  )
  setorder(sub_dt, v, ts, cp, eid)

  v_sorted <- sub_dt$v
  cp_sorted <- sub_dt$cp
  ts_sorted <- sub_dt$ts
  amt_sorted <- sub_dt$amt
  n_rows <- length(v_sorted)
  band_width <- max_amount - min_amount

  brk <- if (n_rows == 1L) 1L else c(which(v_sorted[-1L] != v_sorted[-n_rows]), n_rows)
  starts <- c(1L, brk[-length(brk)] + 1L)

  alerts <- list()
  for (g_idx in seq_along(brk)) {
    s_idx <- starts[g_idx]
    e_idx <- brk[g_idx]
    q <- e_idx - s_idx + 1L
    if (q < min_tx_count) next

    v_id <- v_sorted[s_idx]
    b_ts <- ts_sorted[s_idx:e_idx]
    b_amt <- amt_sorted[s_idx:e_idx]
    b_cp <- cp_sorted[s_idx:e_idx]

    cp_uniq <- unique(b_cp)
    cp_key <- match(b_cp, cp_uniq)
    cp_cnt <- integer(length(cp_uniq))

    left <- 1L
    dist_cp <- 0L
    win_sum <- 0.0
    best_set <- FALSE
    best_tot <- -Inf
    best_tx <- 0L
    best_cp <- 0L
    best_span <- Inf
    best_start <- Inf
    best_l <- 0L
    best_r <- 0L
    union_count <- 0L
    active_union_l <- 0L
    active_union_r <- 0L
    has_active_union <- FALSE

    for (right in seq_len(q)) {
      k_r <- cp_key[right]
      old_c <- cp_cnt[k_r]
      cp_cnt[k_r] <- old_c + 1L
      if (old_c == 0L) dist_cp <- dist_cp + 1L
      win_sum <- win_sum + b_amt[right]
      ts_r <- b_ts[right]

      while (ts_r - b_ts[left] > window_seconds) {
        k_l <- cp_key[left]
        new_c <- cp_cnt[k_l] - 1L
        cp_cnt[k_l] <- new_c
        if (new_c == 0L) dist_cp <- dist_cp - 1L
        win_sum <- win_sum - b_amt[left]
        left <- left + 1L
      }

      tx_cnt <- right - left + 1L
      if (tx_cnt < min_tx_count || dist_cp < min_distinct_cp) next
      if (win_sum < min_aggregate_amount * (1.0 - 1.0e-12)) next
      exact_sum <- neumaier_sum(b_amt[left:right])
      if (exact_sum < min_aggregate_amount) next

      if (has_active_union && left <= active_union_r + 1L) {
        if (right > active_union_r) active_union_r <- right
      } else {
        if (has_active_union) {
          union_count <- union_count + (active_union_r - active_union_l + 1L)
        }
        active_union_l <- left
        active_union_r <- right
        has_active_union <- TRUE
      }

      start_ts <- b_ts[left]
      span <- ts_r - start_ts
      better <- !best_set ||
        (exact_sum > best_tot) ||
        (exact_sum == best_tot && tx_cnt > best_tx) ||
        (exact_sum == best_tot && tx_cnt == best_tx && dist_cp > best_cp) ||
        (exact_sum == best_tot && tx_cnt == best_tx && dist_cp == best_cp && span < best_span) ||
        (exact_sum == best_tot && tx_cnt == best_tx && dist_cp == best_cp && span == best_span && start_ts < best_start)
      if (better) {
        best_set <- TRUE
        best_tot <- exact_sum
        best_tx <- tx_cnt
        best_cp <- dist_cp
        best_span <- span
        best_start <- start_ts
        best_l <- left
        best_r <- right
      }
    }

    if (has_active_union) {
      union_count <- union_count + (active_union_r - active_union_l + 1L)
    }

    if (best_set) {
      win_amts <- b_amt[best_l:best_r]
      total_amt <- neumaier_sum(win_amts)
      c_n <- as.numeric(best_r - best_l + 1L)
      k_n <- as.numeric(best_cp)
      mean_amt <- total_amt / c_n
      mean_prox <- neumaier_sum((win_amts - min_amount) / band_width) / c_n
      intensity <- (total_amt / ctr_threshold) * (0.5 + 0.5 * mean_prox) * (k_n / c_n)

      counts_out[v_id] <- as.integer(union_count)
      intensity_out[v_id] <- intensity

      alerts[[length(alerts) + 1L]] <- list(
        account = account_ids[v_id],
        vertex = as.integer(v_id - 1L),
        tx_count = as.integer(best_r - best_l + 1L),
        distinct_counterparties = as.integer(best_cp),
        total_amount = total_amt,
        mean_amount = mean_amt,
        intensity_score = intensity,
        total_qualifying_edges = as.integer(union_count),
        window_start = b_ts[best_l],
        window_end = b_ts[best_r]
      )
    }
  }

  if (length(alerts) > 1L) {
    int_vec <- vapply(alerts, function(a) a$intensity_score, numeric(1L))
    vid_vec <- vapply(alerts, function(a) a$vertex, integer(1L))
    alerts <- alerts[order(-int_vec, vid_vec)]
  }
  list(alerts = json_array(alerts), counts = counts_out, intensity = intensity_out)
}

detect_structuring <- function(g, ctr_threshold = 10000.0, min_amount = 8000.0,
                               max_amount = 10000.0, window_seconds = 86400.0,
                               min_tx_count = 3L, min_distinct_cp = 2L,
                               min_aggregate_amount = 10000.0) {
  band_mask <- (g$amount >= min_amount) & (g$amount < max_amount)
  band_eids <- which(band_mask)
  total_band_edges <- length(band_eids)

  b_src <- g$src_idx[band_eids]
  b_dst <- g$dst_idx[band_eids]
  b_ts <- g$ts[band_eids]
  b_amt <- g$amount[band_eids]

  fi_res <- sweep_structuring_direction(
    v_vec = b_dst, cp_vec = b_src,
    b_ts_all = b_ts, b_amt_all = b_amt, b_eid_all = band_eids,
    account_ids = g$account_ids, n_vertices = g$num_vertices,
    ctr_threshold = ctr_threshold, min_amount = min_amount, max_amount = max_amount,
    window_seconds = window_seconds, min_tx_count = min_tx_count,
    min_distinct_cp = min_distinct_cp, min_aggregate_amount = min_aggregate_amount
  )
  fo_res <- sweep_structuring_direction(
    v_vec = b_src, cp_vec = b_dst,
    b_ts_all = b_ts, b_amt_all = b_amt, b_eid_all = band_eids,
    account_ids = g$account_ids, n_vertices = g$num_vertices,
    ctr_threshold = ctr_threshold, min_amount = min_amount, max_amount = max_amount,
    window_seconds = window_seconds, min_tx_count = min_tx_count,
    min_distinct_cp = min_distinct_cp, min_aggregate_amount = min_aggregate_amount
  )

  report <- list(
    total_band_edges_scanned = as.integer(total_band_edges),
    fan_in_count = as.integer(length(fi_res$alerts)),
    fan_out_count = as.integer(length(fo_res$alerts)),
    fan_in_alerts = fi_res$alerts,
    fan_out_alerts = fo_res$alerts
  )
  list(
    report = report,
    fan_in_counts = fi_res$counts,
    fan_out_counts = fo_res$counts,
    max_intensity = pmax(fi_res$intensity, fo_res$intensity)
  )
}

# ---------------------------------------------------------------------------
# 4. Bounded-Length Cycles & Layering Chains
# ---------------------------------------------------------------------------

detect_topological_cycles_algebraic <- function(g, min_length = 2L, max_length = 4L) {
  n <- g$num_vertices
  nl <- g$src_idx != g$dst_idx
  if (!any(nl)) {
    counts_empty <- lapply(seq.int(min_length, max_length), function(L) {
      list(length = as.integer(L), count = 0L)
    })
    return(list(
      report = list(
        total_cycles = 0L,
        truncated = FALSE,
        count_by_length = json_array(counts_empty)
      ),
      cycle_part = numeric(n)
    ))
  }

  # Binary simple loopless adjacency matrix A (parallel arcs collapsed to 1.0).
  A <- Matrix::sparseMatrix(
    i = g$src_idx[nl],
    j = g$dst_idx[nl],
    x = 1.0,
    dims = c(n, n),
    repr = "C"
  )
  A@x[] <- 1.0
  AT <- Matrix::t(A)
  B <- A %*% A

  b <- unname(as.numeric(Matrix::diag(B)))
  tr_a2 <- sum(b)
  c2 <- round(tr_a2 / 2.0)

  part <- numeric(n)
  count_by_length <- list()
  total <- 0.0
  if (min_length <= 2L && 2L <= max_length) {
    count_by_length[[length(count_by_length) + 1L]] <- list(length = 2L, count = c2)
    total <- total + c2
    part <- part + b
  }
  if (max_length >= 3L) {
    c3_v <- as.numeric(Matrix::rowSums(B * AT))
    c3 <- round(sum(c3_v) / 3.0)
    if (min_length <= 3L && 3L <= max_length) {
      count_by_length[[length(count_by_length) + 1L]] <- list(length = 3L, count = c3)
      total <- total + c3
      part <- part + c3_v
    }
  }
  if (max_length >= 4L) {
    BT <- Matrix::t(B)
    tr_a4_v <- as.numeric(Matrix::rowSums(B * BT))
    mutual <- A * AT
    non_simple_2 <- as.numeric(mutual %*% (b - 1.0))
    c4_v <- tr_a4_v - (b * b) - non_simple_2
    c4 <- round(sum(c4_v) / 4.0)
    if (min_length <= 4L && 4L <= max_length) {
      count_by_length[[length(count_by_length) + 1L]] <- list(length = 4L, count = c4)
      total <- total + c4
      part <- part + c4_v
    }
  }

  list(
    report = list(
      total_cycles = total,
      truncated = FALSE,
      count_by_length = json_array(count_by_length)
    ),
    cycle_part = part
  )
}

detect_temporal_cycles <- function(g, min_length = 2L, max_length = 4L,
                                   max_window_seconds = 86400.0,
                                   min_amount = 1000.0,
                                   min_retention_ratio = 0.80,
                                   max_retention_ratio = 1.05,
                                   max_cycles = NULL) {
  if (min_length < 2L || max_length < min_length || max_length > 4L) {
    stop("detect_temporal_cycles supports 2 <= min_length <= max_length <= 4")
  }
  keep_e <- (g$amount >= min_amount) & (g$src_idx != g$dst_idx)
  lens <- seq.int(min_length, max_length)
  counts <- setNames(numeric(length(lens)), as.character(lens))
  total <- 0.0
  truncated <- FALSE

  if (any(keep_e)) {
    eids <- which(keep_e)
    edges_dt <- data.table(
      eid = eids,
      src = g$src_idx[eids],
      dst = g$dst_idx[eids],
      amount = g$amount[eids],
      ts = g$ts[eids]
    )
    setkeyv(edges_dt, c("src", "ts", "amount"))

    lo_mult <- min_retention_ratio * (1.0 - 1.0e-12)
    hi_mult <- max_retention_ratio * (1.0 + 1.0e-12)

    # Hop 1 edges (v0 -> v1, v0 != v1)
    paths <- data.table(
      e0 = edges_dt$eid,
      v0 = edges_dt$src,
      v1 = edges_dt$dst,
      t0 = edges_dt$ts,
      w0 = edges_dt$amount,
      t_prev = edges_dt$ts,
      t_hi = if (is.null(max_window_seconds)) rep(Inf, nrow(edges_dt)) else edges_dt$ts + max_window_seconds,
      w_prev = edges_dt$amount,
      w_lo = edges_dt$amount * lo_mult,
      w_hi = edges_dt$amount * hi_mult,
      prev_u = edges_dt$dst,
      min_e_after = rep(Inf, nrow(edges_dt))
    )

    for (L in seq.int(2L, max_length)) {
      if (nrow(paths) == 0L || truncated) break

      if (L == 2L) {
        nxt <- edges_dt[
          paths,
          on = .(src = prev_u, ts >= t_prev, ts <= t_hi, amount >= w_lo, amount <= w_hi),
          nomatch = NULL,
          allow.cartesian = TRUE,
          .(
            e0 = i.e0, v0 = i.v0, v1 = i.v1,
            t0 = i.t0, w0 = i.w0, t_hi = i.t_hi, w_prev = i.w_prev, min_e_after = i.min_e_after,
            new_eid = x.eid, new_dst = x.dst, new_ts = x.ts, new_amt = x.amount
          )
        ]
      } else if (L == 3L) {
        nxt <- edges_dt[
          paths,
          on = .(src = prev_u, ts >= t_prev, ts <= t_hi, amount >= w_lo, amount <= w_hi),
          nomatch = NULL,
          allow.cartesian = TRUE,
          .(
            e0 = i.e0, v0 = i.v0, v1 = i.v1, v2 = i.v2,
            t0 = i.t0, w0 = i.w0, t_hi = i.t_hi, w_prev = i.w_prev, min_e_after = i.min_e_after,
            new_eid = x.eid, new_dst = x.dst, new_ts = x.ts, new_amt = x.amount
          )
        ]
      } else {
        nxt <- edges_dt[
          paths,
          on = .(src = prev_u, ts >= t_prev, ts <= t_hi, amount >= w_lo, amount <= w_hi),
          nomatch = NULL,
          allow.cartesian = TRUE,
          .(
            e0 = i.e0, v0 = i.v0, v1 = i.v1, v2 = i.v2, v3 = i.v3,
            t0 = i.t0, w0 = i.w0, t_hi = i.t_hi, w_prev = i.w_prev, min_e_after = i.min_e_after,
            new_eid = x.eid, new_dst = x.dst, new_ts = x.ts, new_amt = x.amount
          )
        ]
      }

      if (nrow(nxt) == 0L) break
      ratio <- nxt$new_amt / nxt$w_prev
      ok_ret <- (ratio >= min_retention_ratio) & (ratio <= max_retention_ratio)
      nxt <- nxt[ok_ret]
      if (nrow(nxt) == 0L) break

      # Check closing cycles (new_dst == v0).
      if (L >= min_length) {
        is_close <- nxt$new_dst == nxt$v0
        if (any(is_close)) {
          cl <- nxt[is_close]
          wrap_ratio <- cl$w0 / cl$new_amt
          wrap_ok <- (wrap_ratio >= min_retention_ratio) & (wrap_ratio <= max_retention_ratio)
          bad_tie <- (cl$new_ts == cl$t0) & wrap_ok & ((cl$new_eid < cl$e0) | (cl$min_e_after < cl$e0))
          k_add <- as.numeric(sum(!bad_tie))
          if (k_add > 0.0) {
            if (!is.null(max_cycles) && (total + k_add > max_cycles)) {
              rem <- max_cycles - total
              counts[[as.character(L)]] <- counts[[as.character(L)]] + rem
              total <- as.numeric(max_cycles)
              truncated <- TRUE
              break
            }
            counts[[as.character(L)]] <- counts[[as.character(L)]] + k_add
            total <- total + k_add
          }
        }
      }

      if (L >= max_length) break

      # Extend only non-closing, vertex-simple paths.
      if (L == 2L) {
        ext <- nxt[new_dst != v0]
        if (nrow(ext) == 0L) break
        paths <- data.table(
          e0 = ext$e0, v0 = ext$v0, v1 = ext$v1, v2 = ext$new_dst,
          t0 = ext$t0, w0 = ext$w0, t_prev = ext$new_ts, t_hi = ext$t_hi,
          w_prev = ext$new_amt, w_lo = ext$new_amt * lo_mult, w_hi = ext$new_amt * hi_mult,
          prev_u = ext$new_dst,
          min_e_after = pmin(ext$min_e_after, ext$new_eid)
        )
      } else if (L == 3L) {
        ext <- nxt[(new_dst != v0) & (new_dst != v1)]
        if (nrow(ext) == 0L) break
        paths <- data.table(
          e0 = ext$e0, v0 = ext$v0, v1 = ext$v1, v2 = ext$v2, v3 = ext$new_dst,
          t0 = ext$t0, w0 = ext$w0, t_prev = ext$new_ts, t_hi = ext$t_hi,
          w_prev = ext$new_amt, w_lo = ext$new_amt * lo_mult, w_hi = ext$new_amt * hi_mult,
          prev_u = ext$new_dst,
          min_e_after = pmin(ext$min_e_after, ext$new_eid)
        )
      }
    }
  }

  count_by_length <- lapply(lens, function(L) {
    list(length = as.integer(L), count = counts[[as.character(L)]])
  })
  list(
    total_cycles = total,
    truncated = truncated,
    count_by_length = json_array(count_by_length)
  )
}

detect_layering_chains <- function(g, min_hops = 3L, max_hops = 6L,
                                   min_initial_amount = 10000.0,
                                   max_hop_delay_seconds = 86400.0,
                                   max_total_duration_seconds = 604800.0,
                                   min_hop_retention = 0.85,
                                   max_hop_retention = 1.02,
                                   min_cum_retention = 0.50,
                                   max_cum_retention = 1.10,
                                   max_chains = NULL) {
  n <- g$num_vertices
  hops_seq <- seq.int(min_hops, max_hops)
  counts <- setNames(numeric(length(hops_seq)), as.character(hops_seq))
  layering_part <- numeric(n)
  total <- 0.0
  truncated <- FALSE

  ns <- g$src_idx != g$dst_idx
  init_mask <- ns & (g$amount >= min_initial_amount)

  if (any(init_mask)) {
    # Exact lower bound on any edge reachable within max_hops at min_hop_retention.
    min_edge_amt <- if (min_hop_retention < 1.0) {
      min_initial_amount * (min_hop_retention^(max_hops - 1L)) * (1.0 - 1.0e-9)
    } else {
      min_initial_amount * (1.0 - 1.0e-9)
    }
    cand_e <- ns & (g$amount >= min_edge_amt)
    # Candidate non-self-loop edges indexed on (src, ts, amount) for fast non-equi joins.
    edges_dt <- data.table(
      src = g$src_idx[cand_e],
      dst = g$dst_idx[cand_e],
      amount = g$amount[cand_e],
      ts = g$ts[cand_e]
    )
    setkeyv(edges_dt, c("src", "ts", "amount"))

    lo_mult <- min_hop_retention * (1.0 - 1.0e-12)
    hi_mult <- max_hop_retention * (1.0 + 1.0e-12)

    i_idx <- which(init_mask)
    i_ts <- g$ts[i_idx]
    i_amt <- g$amount[i_idx]
    # Track visited vertices as an integer matrix for arbitrary max_hops.
    visited_mat <- cbind(g$src_idx[i_idx], g$dst_idx[i_idx])
    paths <- data.table(
      t0 = i_ts,
      t_prev = i_ts,
      t_hi = pmin(i_ts + max_hop_delay_seconds, i_ts + max_total_duration_seconds),
      w0 = i_amt,
      w_prev = i_amt,
      w_lo = i_amt * lo_mult,
      w_hi = i_amt * hi_mult,
      prev_u = g$dst_idx[i_idx]
    )

    for (h in seq.int(2L, max_hops)) {
      if (nrow(paths) == 0L || truncated) break
      paths[, row_id := seq_len(.N)]

      nxt <- edges_dt[
        paths,
        on = .(src = prev_u, ts >= t_prev, ts <= t_hi, amount >= w_lo, amount <= w_hi),
        nomatch = NULL,
        allow.cartesian = TRUE,
        .(
          row_id = i.row_id,
          t0 = i.t0,
          w0 = i.w0,
          w_prev = i.w_prev,
          new_dst = x.dst,
          new_ts = x.ts,
          new_amt = x.amount
        )
      ]
      if (nrow(nxt) == 0L) break

      ratio <- nxt$new_amt / nxt$w_prev
      ok <- (ratio >= min_hop_retention) & (ratio <= max_hop_retention)
      if (!any(ok)) break
      nxt <- nxt[ok]

      # Filter out candidates revisiting any vertex already on the path.
      p_rids <- nxt$row_id
      cand_dst <- nxt$new_dst
      simple <- rep(TRUE, length(cand_dst))
      for (col_j in seq_len(ncol(visited_mat))) {
        simple <- simple & (cand_dst != visited_mat[p_rids, col_j])
      }
      if (!any(simple)) break
      nxt <- nxt[simple]

      if (h >= min_hops) {
        cum_ret <- nxt$new_amt / nxt$w0
        hit_idx <- which((cum_ret >= min_cum_retention) & (cum_ret <= max_cum_retention))
        k_add <- as.numeric(length(hit_idx))
        if (k_add > 0.0) {
          if (!is.null(max_chains) && (total + k_add > max_chains)) {
            rem <- as.integer(max_chains - total)
            if (rem > 0L) {
              hit_idx <- hit_idx[seq_len(rem)]
              rids_hit <- nxt$row_id[hit_idx]
              for (col_j in seq_len(ncol(visited_mat))) {
                layering_part <- layering_part + as.numeric(tabulate(visited_mat[rids_hit, col_j], nbins = n))
              }
              layering_part <- layering_part + as.numeric(tabulate(nxt$new_dst[hit_idx], nbins = n))
              counts[[as.character(h)]] <- counts[[as.character(h)]] + as.numeric(rem)
            }
            total <- as.numeric(max_chains)
            truncated <- TRUE
            break
          }
          rids_hit <- nxt$row_id[hit_idx]
          for (col_j in seq_len(ncol(visited_mat))) {
            layering_part <- layering_part + as.numeric(tabulate(visited_mat[rids_hit, col_j], nbins = n))
          }
          layering_part <- layering_part + as.numeric(tabulate(nxt$new_dst[hit_idx], nbins = n))
          counts[[as.character(h)]] <- counts[[as.character(h)]] + k_add
          total <- total + k_add
        }
      }

      if (h >= max_hops) break

      new_ts <- nxt$new_ts
      new_amt <- nxt$new_amt
      t0_v <- nxt$t0
      visited_mat <- cbind(visited_mat[nxt$row_id, , drop = FALSE], nxt$new_dst)
      paths <- data.table(
        t0 = t0_v,
        t_prev = new_ts,
        t_hi = pmin(new_ts + max_hop_delay_seconds, t0_v + max_total_duration_seconds),
        w0 = nxt$w0,
        w_prev = new_amt,
        w_lo = new_amt * lo_mult,
        w_hi = new_amt * hi_mult,
        prev_u = nxt$new_dst
      )
    }
  }

  count_by_hops <- lapply(hops_seq, function(h) {
    list(hops = as.integer(h), count = counts[[as.character(h)]])
  })
  list(
    report = list(
      total_chains = total,
      truncated = truncated,
      count_by_hops = json_array(count_by_hops)
    ),
    layering_part = layering_part
  )
}

# ---------------------------------------------------------------------------
# 5. Sparse Power-Iteration PageRank & PPR (Matrix dgCMatrix)
# ---------------------------------------------------------------------------

build_transition_matrix_T <- function(g) {
  n <- g$num_vertices
  if (g$num_edges == 0L) {
    return(list(
      P_T = Matrix::Matrix(0.0, nrow = n, ncol = n, sparse = TRUE),
      dangling_idx = seq_len(n)
    ))
  }

  # P_T[dst, src] = sum_e w_e(src -> dst); colSums(P_T)[src] = outgoing weight.
  P_T <- Matrix::sparseMatrix(
    i = g$dst_idx,
    j = g$src_idx,
    x = g$amount,
    dims = c(n, n),
    repr = "C"
  )
  out_w <- Matrix::colSums(P_T)
  dangling_idx <- which(out_w == 0.0)
  inv_out <- numeric(n)
  pos <- out_w > 0.0
  inv_out[pos] <- 1.0 / out_w[pos]
  P_T@x <- P_T@x * rep.int(inv_out, diff(P_T@p))

  list(P_T = P_T, dangling_idx = dangling_idx)
}

solve_pagerank <- function(P_T, dangling_idx, n, personalization = NULL,
                           damping = 0.85, tol = 1.0e-12, max_iter = 500L,
                           dangling_policy = "personalization") {
  if (is.null(personalization)) {
    v <- rep(1.0 / n, n)
    d <- v
  } else {
    v <- as.numeric(personalization)
    v <- v / sum(v)
    d <- if (dangling_policy == "personalization") v else rep(1.0 / n, n)
  }

  r_curr <- v
  one_minus_alpha <- 1.0 - damping
  has_dangling <- length(dangling_idx) > 0L
  dangling_mass <- if (has_dangling) sum(r_curr[dangling_idx]) else 0.0
  iterations <- 0L
  residual_l1 <- Inf
  converged <- FALSE

  for (it in seq_len(max_iter)) {
    iterations <- it
    r_next <- damping * as.numeric(P_T %*% r_curr) +
      (damping * dangling_mass) * d +
      one_minus_alpha * v
    r_sum <- sum(r_next)
    if (r_sum > 0.0) r_next <- r_next / r_sum
    residual_l1 <- sum(abs(r_next - r_curr))
    dangling_mass <- if (has_dangling) sum(r_next[dangling_idx]) else 0.0
    r_curr <- r_next
    if (residual_l1 <= tol) {
      converged <- TRUE
      break
    }
  }

  list(
    scores = r_curr,
    iterations = as.integer(iterations),
    converged = converged,
    residual_l1 = residual_l1,
    error_bound_l1 = (damping / one_minus_alpha) * residual_l1,
    dangling_mass = dangling_mass,
    sum_scores = sum(r_curr)
  )
}

format_pagerank_result <- function(g, res, top = 20L, include_full_scores = TRUE) {
  scores <- res$scores
  n <- g$num_vertices
  ord <- order(-scores, seq_len(n))
  top_k <- min(as.integer(top), n)
  top_idx <- ord[seq_len(top_k)]
  top_accounts <- lapply(top_idx, function(i) {
    list(
      account = g$account_ids[i],
      vertex = as.integer(i - 1L),
      score = scores[i]
    )
  })

  out <- list(
    num_vertices = g$num_vertices,
    num_edges = g$num_edges,
    iterations = res$iterations,
    converged = res$converged,
    residual_l1 = res$residual_l1,
    error_bound_l1 = res$error_bound_l1,
    dangling_mass = res$dangling_mass,
    sum_scores = res$sum_scores,
    top_accounts = json_array(top_accounts)
  )
  if (include_full_scores) {
    out$scores <- json_array(scores)
  }
  out
}

# ---------------------------------------------------------------------------
# 6. Integrated 16-Feature Account Matrix & Liu-Ting-Zhou (2008) iForest
# ---------------------------------------------------------------------------

build_aml_features <- function(g, fi_counts, fo_counts, max_intensity,
                               cycle_part, layering_part, pr_scores, ppr_scores) {
  n <- g$num_vertices
  d_out <- as.numeric(tabulate(g$src_idx, nbins = n))
  d_in <- as.numeric(tabulate(g$dst_idx, nbins = n))
  d_tot <- d_out + d_in

  s_out <- numeric(n)
  s_in <- numeric(n)
  distinct_cp <- numeric(n)
  if (g$num_edges > 0L) {
    out_dt <- data.table(u = g$src_idx, w = g$amount)[, .(s = sum(w)), by = u]
    s_out[out_dt$u] <- out_dt$s
    in_dt <- data.table(v = g$dst_idx, w = g$amount)[, .(s = sum(w)), by = v]
    s_in[in_dt$v] <- in_dt$s
    cp_dt <- unique(data.table(
      u = c(g$src_idx, g$dst_idx),
      v = c(g$dst_idx, g$src_idx)
    ))
    distinct_cp <- as.numeric(tabulate(cp_dt$u, nbins = n))
  }

  mean_out <- ifelse(d_out > 0.0, s_out / pmax(d_out, 1.0), 0.0)
  mean_in <- ifelse(d_in > 0.0, s_in / pmax(d_in, 1.0), 0.0)

  std_out <- numeric(n)
  if (g$num_edges > 0L) {
    diff_sq <- (g$amount - mean_out[g$src_idx])^2
    ss_dt <- data.table(u = g$src_idx, d2 = diff_sq)[, .(ss = sum(d2)), by = u]
    sum_sq <- numeric(n)
    sum_sq[ss_dt$u] <- ss_dt$ss
    ok2 <- d_out >= 2.0
    std_out[ok2] <- sqrt(pmax(0.0, sum_sq[ok2] / (d_out[ok2] - 1.0)))
  }

  X <- matrix(0.0, nrow = n, ncol = 16L)
  X[, 1L] <- log1p(d_out)
  X[, 2L] <- log1p(d_in)
  X[, 3L] <- log1p(s_out)
  X[, 4L] <- log1p(s_in)
  X[, 5L] <- (s_out - s_in) / (s_out + s_in + 1.0e-12)
  X[, 6L] <- distinct_cp / pmax(1.0, d_tot)
  X[, 7L] <- log1p(mean_out)
  X[, 8L] <- log1p(std_out)
  X[, 9L] <- log1p(mean_in)
  X[, 10L] <- as.numeric(fi_counts)
  X[, 11L] <- as.numeric(fo_counts)
  X[, 12L] <- max_intensity
  X[, 13L] <- log1p(cycle_part)
  X[, 14L] <- log1p(layering_part)
  X[, 15L] <- log10(1.0e-15 + pr_scores)
  X[, 16L] <- log10(1.0e-15 + ppr_scores)
  X
}

run_iforest <- function(X, num_trees = 200L, subsample_size = 256L, seed = 42L,
                        score_threshold = 0.60, top = 20L,
                        include_full_scores = FALSE, account_ids = NULL) {
  set.seed(as.integer(seed))
  n <- nrow(X)
  p <- ncol(X)
  psi <- min(as.integer(subsample_size), n)
  hmax <- as.integer(ceiling(log2(max(psi, 2L))))
  c_psi <- bst_c(as.numeric(psi))
  c_lut <- vapply(seq_len(psi), function(k) bst_c(as.numeric(k)), numeric(1L))
  max_nodes <- max(1L, 2L * psi - 1L)

  path_sum <- numeric(n)
  fit_ms <- 0.0
  score_ms <- 0.0
  n_dbl <- as.double(n)

  for (t in seq_len(num_trees)) {
    t_f <- proc.time()[["elapsed"]]
    sub_idx <- if (psi == n) seq_len(n) else sample.int(n, psi, replace = FALSE)
    Xs <- X[sub_idx, , drop = FALSE]

    n_feat <- integer(max_nodes)
    n_split <- numeric(max_nodes)
    n_left <- integer(max_nodes)
    n_right <- integer(max_nodes)
    n_size <- integer(max_nodes)
    stk_lo <- integer(max_nodes)
    stk_hi <- integer(max_nodes)
    stk_dep <- integer(max_nodes)
    stk_id <- integer(max_nodes)

    perm <- seq_len(psi)
    n_cnt <- 1L
    stk_top <- 1L
    stk_lo[1L] <- 1L
    stk_hi[1L] <- psi
    stk_dep[1L] <- 0L
    stk_id[1L] <- 1L

    while (stk_top > 0L) {
      lo <- stk_lo[stk_top]
      hi <- stk_hi[stk_top]
      dep <- stk_dep[stk_top]
      nid <- stk_id[stk_top]
      stk_top <- stk_top - 1L
      sz <- hi - lo + 1L
      if (dep >= hmax || sz <= 1L) {
        n_size[nid] <- sz
        next
      }
      sub_p <- perm[lo:hi]
      active <- integer(p)
      cmin <- numeric(p)
      cmax <- numeric(p)
      n_act <- 0L
      for (j in seq_len(p)) {
        colv <- Xs[sub_p, j]
        mn_j <- min(colv)
        mx_j <- max(colv)
        if (mn_j < mx_j) {
          n_act <- n_act + 1L
          active[n_act] <- j
          cmin[n_act] <- mn_j
          cmax[n_act] <- mx_j
        }
      }
      if (n_act == 0L) {
        n_size[nid] <- sz
        next
      }
      pick <- if (n_act == 1L) 1L else sample.int(n_act, 1L)
      q <- active[pick]
      mn <- cmin[pick]
      mx <- cmax[pick]
      sp <- mn + stats::runif(1L) * (mx - mn)
      if (sp <= mn) sp <- mn + 0.5 * (mx - mn)
      if (sp <= mn) sp <- mx
      if (sp > mx) sp <- mx

      is_left <- Xs[sub_p, q] < sp
      n_left_sz <- sum(is_left)
      if (n_left_sz == 0L || n_left_sz == sz) {
        n_size[nid] <- sz
        next
      }
      perm[lo:(lo + n_left_sz - 1L)] <- sub_p[is_left]
      perm[(lo + n_left_sz):hi] <- sub_p[!is_left]

      lid <- n_cnt + 1L
      rid <- n_cnt + 2L
      n_cnt <- n_cnt + 2L
      n_feat[nid] <- q
      n_split[nid] <- sp
      n_left[nid] <- lid
      n_right[nid] <- rid

      stk_top <- stk_top + 1L
      stk_lo[stk_top] <- lo
      stk_hi[stk_top] <- lo + n_left_sz - 1L
      stk_dep[stk_top] <- dep + 1L
      stk_id[stk_top] <- lid

      stk_top <- stk_top + 1L
      stk_lo[stk_top] <- lo + n_left_sz
      stk_hi[stk_top] <- hi
      stk_dep[stk_top] <- dep + 1L
      stk_id[stk_top] <- rid
    }
    fit_ms <- fit_ms + elapsed_ms_since(t_f)

    t_s <- proc.time()[["elapsed"]]
    cur_node <- rep.int(1L, n)
    cur_dep <- integer(n)
    for (d in seq_len(hmax)) {
      fq <- n_feat[cur_node]
      r_int <- which(fq > 0L)
      if (length(r_int) == 0L) break
      nd_int <- cur_node[r_int]
      f_int <- fq[r_int]
      vals <- X[(as.double(f_int - 1L) * n_dbl) + as.double(r_int)]
      go_left <- vals < n_split[nd_int]
      cur_node[r_int] <- ifelse(go_left, n_left[nd_int], n_right[nd_int])
      cur_dep[r_int] <- cur_dep[r_int] + 1L
    }
    path_sum <- path_sum + cur_dep + c_lut[n_size[cur_node]]
    score_ms <- score_ms + elapsed_ms_since(t_s)
  }

  scores <- 2.0^(-(path_sum / as.numeric(num_trees)) / c_psi)
  flagged_count <- as.integer(sum(scores >= score_threshold))
  ord <- order(-scores, seq_len(n))
  top_k <- min(as.integer(top), n)
  top_anomalies <- lapply(ord[seq_len(top_k)], function(i) {
    entry <- list()
    if (!is.null(account_ids)) {
      entry$account <- account_ids[i]
    }
    entry$row <- as.integer(i - 1L)
    entry$score <- scores[i]
    entry
  })

  out <- list(
    num_rows = as.integer(n),
    num_trees = as.integer(num_trees),
    effective_subsample_size = as.integer(psi),
    seed = as.integer(seed),
    c_psi = c_psi,
    threshold_used = score_threshold,
    flagged_count = flagged_count,
    mean_score = sum(scores) / as.numeric(n),
    std_score = if (n >= 2L) stats::sd(scores) else 0.0,
    min_score = min(scores),
    max_score = max(scores),
    top_anomalies = json_array(top_anomalies)
  )
  if (include_full_scores) {
    out$scores <- json_array(scores)
  }
  list(report = out, fit_ms = fit_ms, score_ms = score_ms)
}

# ---------------------------------------------------------------------------
# Full Pipeline Runner (Matches Rust, Python & Stata 7-Stage Benchmark)
# ---------------------------------------------------------------------------

run_graph_suite <- function(g, ppr_seed_spec, run_temporal_cycles = TRUE,
                            max_chains = NULL, num_trees = 200L, iforest_seed = 42L,
                            include_full = TRUE, top = 20L) {
  t_total <- proc.time()[["elapsed"]]

  t0 <- proc.time()[["elapsed"]]
  benford <- analyze_benford_suite(g$amount, include_all_digits = include_full)
  benford_ms <- elapsed_ms_since(t0)

  t1 <- proc.time()[["elapsed"]]
  st_out <- detect_structuring(g)
  structuring_ms <- elapsed_ms_since(t1)

  t2 <- proc.time()[["elapsed"]]
  topo_out <- detect_topological_cycles_algebraic(g, min_length = 2L, max_length = 4L)
  temp_cycles <- if (run_temporal_cycles) {
    detect_temporal_cycles(g, min_length = 2L, max_length = 4L,
                           max_window_seconds = 86400.0, min_amount = 1000.0)
  } else {
    NULL
  }
  lay_out <- detect_layering_chains(g, min_hops = 3L, max_hops = 6L, max_chains = max_chains)
  motifs_ms <- elapsed_ms_since(t2)

  t3 <- proc.time()[["elapsed"]]
  tr <- build_transition_matrix_T(g)
  pr <- solve_pagerank(tr$P_T, tr$dangling_idx, g$num_vertices)
  pagerank_ms <- elapsed_ms_since(t3)

  seed_list <- parse_seeds(g, ppr_seed_spec)
  v_seed <- numeric(g$num_vertices)
  for (s in seed_list) {
    v_seed[s$vertex_1b] <- v_seed[s$vertex_1b] + s$weight
  }

  t4 <- proc.time()[["elapsed"]]
  ppr <- solve_pagerank(tr$P_T, tr$dangling_idx, g$num_vertices, personalization = v_seed)
  ppr_ms <- elapsed_ms_since(t4)

  t5 <- proc.time()[["elapsed"]]
  X <- build_aml_features(
    g,
    fi_counts = st_out$fan_in_counts,
    fo_counts = st_out$fan_out_counts,
    max_intensity = st_out$max_intensity,
    cycle_part = topo_out$cycle_part,
    layering_part = lay_out$layering_part,
    pr_scores = pr$scores,
    ppr_scores = ppr$scores
  )
  features_ms <- elapsed_ms_since(t5)

  if_out <- run_iforest(
    X,
    num_trees = num_trees,
    subsample_size = 256L,
    seed = iforest_seed,
    score_threshold = 0.60,
    top = top,
    include_full_scores = include_full,
    account_ids = g$account_ids
  )

  total_ms <- elapsed_ms_since(t_total)

  seed_accounts_out <- json_array(lapply(seed_list, function(s) {
    list(
      account = g$account_ids[s$vertex_1b],
      vertex = as.integer(s$vertex_1b - 1L),
      weight = s$weight
    )
  }))

  metrics <- list(
    graph_summary = graph_summary(g),
    benford = benford,
    structuring = st_out$report,
    motifs = list(
      topological_cycles = topo_out$report,
      temporal_cycles = temp_cycles,
      layering_chains = lay_out$report
    ),
    pagerank = format_pagerank_result(g, pr, top = top, include_full_scores = include_full),
    ppr = list(
      seed_accounts = seed_accounts_out,
      result = format_pagerank_result(g, ppr, top = top, include_full_scores = include_full)
    ),
    iforest = if_out$report
  )
  if (include_full) {
    metrics$account_ids <- json_array(g$account_ids)
  } else {
    fi_list <- unclass(metrics$structuring$fan_in_alerts)
    fo_list <- unclass(metrics$structuring$fan_out_alerts)
    top_k <- as.integer(top)
    metrics$structuring$top_fan_in <- json_array(
      if (length(fi_list) > 0L) fi_list[seq_len(min(top_k, length(fi_list)))] else list()
    )
    metrics$structuring$top_fan_out <- json_array(
      if (length(fo_list) > 0L) fo_list[seq_len(min(top_k, length(fo_list)))] else list()
    )
  }

  timings <- list(
    benford_ms = benford_ms,
    structuring_ms = structuring_ms,
    motifs_ms = motifs_ms,
    pagerank_ms = pagerank_ms,
    ppr_ms = ppr_ms,
    features_ms = features_ms,
    iforest_fit_ms = if_out$fit_ms,
    iforest_score_ms = if_out$score_ms,
    total_compute_ms = total_ms
  )
  list(metrics = metrics, timings = timings)
}

# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

main <- function() {
  repo_root <- resolve_repo_root()
  data_dir <- file.path(repo_root, "benchmarks", "data")
  meta_path <- file.path(data_dir, "metadata.json")
  parity_csv <- file.path(data_dir, "parity.csv")
  scale_csv <- file.path(data_dir, "scale.csv")
  out_json <- file.path(repo_root, "benchmarks", "r_results.json")

  if (!file.exists(parity_csv)) stop(sprintf("Missing parity dataset: %s", parity_csv))
  if (!file.exists(scale_csv)) stop(sprintf("Missing scale dataset: %s", scale_csv))

  parity_seeds <- read_metadata_seeds(meta_path, "parity", "acct_0000:1.0,acct_0001:1.0")
  scale_seeds <- read_metadata_seeds(meta_path, "scale", "acct_00000:1.0,acct_00001:1.0")

  # 1. Parity run on parity.csv (V=2,000, E=10,000)
  t_p_load <- proc.time()[["elapsed"]]
  parity_graph <- load_transaction_graph_csv(parity_csv)
  parity_load_ms <- elapsed_ms_since(t_p_load)

  parity_out <- run_graph_suite(
    parity_graph,
    ppr_seed_spec = parity_seeds,
    run_temporal_cycles = TRUE,
    max_chains = NULL,
    include_full = TRUE,
    top = 20L
  )
  parity_ms <- parity_out$timings$total_compute_ms

  # 2. Scale runs on scale.csv (V=100,000, E=1,000,000)
  # Run 3 timed iterations, or 1 if >15s per run, keeping total R runtime <60s.
  t_s_load <- proc.time()[["elapsed"]]
  scale_graph <- load_transaction_graph_csv(scale_csv)
  scale_load_ms <- elapsed_ms_since(t_s_load)

  scale_runs_ms <- numeric(0L)
  scale_stage_history <- list(
    benford_ms = numeric(0L),
    structuring_ms = numeric(0L),
    motifs_ms = numeric(0L),
    pagerank_ms = numeric(0L),
    ppr_ms = numeric(0L),
    features_ms = numeric(0L),
    iforest_fit_ms = numeric(0L),
    iforest_score_ms = numeric(0L),
    total_compute_ms = numeric(0L)
  )
  scale_out <- NULL
  max_scale_runs <- 3L
  t_scale_wall <- proc.time()[["elapsed"]]

  for (r in seq_len(max_scale_runs)) {
    scale_out <- run_graph_suite(
      scale_graph,
      ppr_seed_spec = scale_seeds,
      run_temporal_cycles = FALSE,
      max_chains = 50000L,
      include_full = FALSE,
      top = 20L
    )
    run_ms <- scale_out$timings$total_compute_ms
    scale_runs_ms <- c(scale_runs_ms, run_ms)
    for (sk in names(scale_stage_history)) {
      scale_stage_history[[sk]] <- c(scale_stage_history[[sk]], scale_out$timings[[sk]])
    }
    if (r == 1L && run_ms > 15000.0) {
      break
    }
    if (elapsed_ms_since(t_scale_wall) + run_ms > 50000.0) {
      break
    }
    gc(FALSE)
  }

  scale_ms_median <- stats::median(scale_runs_ms)
  scale_stage_medians <- lapply(scale_stage_history, stats::median)

  result <- list(
    engine = "R",
    r_version = R.version.string,
    parity_metrics = parity_out$metrics,
    parity_ms = parity_ms,
    parity_load_ms = parity_load_ms,
    parity_stage_timings = parity_out$timings,
    scale_ms_median = scale_ms_median,
    scale_runs_ms = json_array(scale_runs_ms),
    scale_n = scale_graph$num_edges,
    scale_num_vertices = scale_graph$num_vertices,
    scale_load_ms = scale_load_ms,
    scale_stage_timings = scale_stage_medians,
    scale_metrics = scale_out$metrics
  )

  json_text <- to_json(result)
  dir.create(dirname(out_json), recursive = TRUE, showWarnings = FALSE)
  writeLines(json_text, con = out_json, useBytes = TRUE)

  cat(sprintf(
    "R benchmark complete: parity_ms=%.2f, scale_ms_median=%.2f (runs=%d, n=%d), wrote %s\n",
    parity_ms, scale_ms_median, length(scale_runs_ms), scale_graph$num_edges, out_json
  ))
}

main()
