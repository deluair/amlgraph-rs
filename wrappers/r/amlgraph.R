# Zero-extra-crate R wrapper for the pure-Rust `amlgraph` CLI binary.
#
# Marshals R data.frames / data.tables / matrices / vectors to temporary CSVs
# via `data.table::fwrite` (falling back to base `utils::write.csv` only if
# `data.table` is unavailable), invokes the compiled `amlgraph` binary via
# `system2()`, and returns tidy R lists and `data.frame`s.
#
# JSON decoding uses `jsonlite::fromJSON` when installed and falls back to an
# embedded pure base-R RFC-8259 parser so zero extra CRAN packages are required.
#
# Usage:
#   source("wrappers/r/amlgraph.R")
#   res <- amlgraph_estimate("benchmarks/data/parity.csv", full_vectors = TRUE)
#   print(res)
#   head(res$accounts)

# ---------------------------------------------------------------------------
# Internal Helpers: Binary Discovery, CSV Marshaling, JSON Decoding
# ---------------------------------------------------------------------------

.amlgraph_is_executable <- function(path) {
  if (!is.character(path) || length(path) != 1L || !nzchar(path)) {
    return(FALSE)
  }
  if (!file.exists(path) || dir.exists(path)) {
    return(FALSE)
  }
  if (.Platform$OS.type == "windows") {
    return(TRUE)
  }
  file.access(path, mode = 1L) == 0L
}

#' Locate the compiled Rust `amlgraph` executable.
#'
#' Resolution order:
#' 1. Explicit `binary` argument.
#' 2. `AMLGRAPH_BIN` environment variable.
#' 3. `CARGO_TARGET_DIR/{release,debug}/{amlgraph,amlgraph-cli}`.
#' 4. Workspace `target/{release,debug}/{amlgraph,amlgraph-cli}` walking up from
#'    the current working directory.
#' 5. System `PATH` (`amlgraph`, `amlgraph-cli`).
amlgraph_find_binary <- function(binary = NULL) {
  exe_suffix <- if (.Platform$OS.type == "windows") ".exe" else ""
  bin_names <- paste0(c("amlgraph", "amlgraph-cli"), exe_suffix)

  if (!is.null(binary)) {
    p <- path.expand(as.character(binary)[1L])
    if (.amlgraph_is_executable(p)) {
      return(normalizePath(p, mustWork = TRUE))
    }
    stop(sprintf("Explicit amlgraph binary not found or not executable: %s", p), call. = FALSE)
  }

  env_bin <- trimws(Sys.getenv("AMLGRAPH_BIN", unset = ""))
  if (nzchar(env_bin)) {
    p <- path.expand(env_bin)
    if (.amlgraph_is_executable(p)) {
      return(normalizePath(p, mustWork = TRUE))
    }
    stop(sprintf("AMLGRAPH_BIN is set but not executable: %s", p), call. = FALSE)
  }

  candidates <- character(0L)
  target_dir <- trimws(Sys.getenv("CARGO_TARGET_DIR", unset = ""))
  if (nzchar(target_dir)) {
    td <- path.expand(target_dir)
    for (prof in c("release", "debug")) {
      for (nm in bin_names) {
        candidates <- c(candidates, file.path(td, prof, nm))
      }
    }
  }

  cur <- normalizePath(getwd(), mustWork = FALSE)
  for (step in seq_len(5L)) {
    for (prof in c("release", "debug")) {
      for (nm in bin_names) {
        candidates <- c(candidates, file.path(cur, "target", prof, nm))
      }
    }
    parent <- dirname(cur)
    if (identical(parent, cur)) break
    cur <- parent
  }

  for (cand in unique(candidates)) {
    if (.amlgraph_is_executable(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
  }

  for (nm in c("amlgraph", "amlgraph-cli")) {
    found <- unname(Sys.which(nm))
    if (nzchar(found) && .amlgraph_is_executable(found)) {
      return(normalizePath(found, mustWork = TRUE))
    }
  }

  stop(
    paste0(
      "Could not locate compiled `amlgraph` binary. ",
      "Build it with `cargo build --release` or set AMLGRAPH_BIN=/path/to/amlgraph."
    ),
    call. = FALSE
  )
}

# Pure base-R RFC-8259 JSON parser fallback (used only if `jsonlite` is absent).
.amlgraph_parse_json_base <- function(txt) {
  chars <- strsplit(txt, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  pos <- 1L

  ws_chars <- c(" ", "\t", "\n", "\r")
  num_chars <- c("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "e", "E", ".", "+", "-")

  skip_ws <- function() {
    while (pos <= n && chars[pos] %in% ws_chars) {
      pos <<- pos + 1L
    }
  }

  parse_string <- function() {
    pos <<- pos + 1L # consume opening quote
    out <- character(0L)
    start <- pos
    while (pos <= n) {
      ch <- chars[pos]
      if (ch == "\"") {
        if (pos > start) {
          out <- c(out, paste0(chars[start:(pos - 1L)], collapse = ""))
        }
        pos <<- pos + 1L
        return(paste0(out, collapse = ""))
      }
      if (ch == "\\") {
        if (pos > start) {
          out <- c(out, paste0(chars[start:(pos - 1L)], collapse = ""))
        }
        pos <<- pos + 1L
        esc <- chars[pos]
        if (esc == "\"") {
          out <- c(out, "\"")
        } else if (esc == "\\") {
          out <- c(out, "\\")
        } else if (esc == "/") {
          out <- c(out, "/")
        } else if (esc == "b") {
          out <- c(out, "\b")
        } else if (esc == "f") {
          out <- c(out, "\f")
        } else if (esc == "n") {
          out <- c(out, "\n")
        } else if (esc == "r") {
          out <- c(out, "\r")
        } else if (esc == "t") {
          out <- c(out, "\t")
        } else if (esc == "u") {
          hex <- paste0(chars[(pos + 1L):(pos + 4L)], collapse = "")
          out <- c(out, intToUtf8(strtoi(hex, base = 16L)))
          pos <<- pos + 4L
        } else {
          stop(sprintf("Invalid JSON escape sequence: \\%s", esc), call. = FALSE)
        }
        pos <<- pos + 1L
        start <- pos
      } else {
        pos <<- pos + 1L
      }
    }
    stop("Unterminated JSON string.", call. = FALSE)
  }

  parse_number <- function() {
    start <- pos
    while (pos <= n && chars[pos] %in% num_chars) {
      pos <<- pos + 1L
    }
    raw <- paste0(chars[start:(pos - 1L)], collapse = "")
    val <- suppressWarnings(as.numeric(raw))
    if (is.na(val)) {
      stop(sprintf("Invalid JSON number: %s", raw), call. = FALSE)
    }
    val
  }

  parse_array <- function() {
    pos <<- pos + 1L # consume '['
    skip_ws()
    res <- list()
    if (pos <= n && chars[pos] == "]") {
      pos <<- pos + 1L
      return(res)
    }
    idx <- 1L
    repeat {
      skip_ws()
      val <- parse_value()
      if (is.null(val)) {
        res[idx] <- list(NULL)
      } else {
        res[[idx]] <- val
      }
      idx <- idx + 1L
      skip_ws()
      if (pos > n) stop("Unterminated JSON array.", call. = FALSE)
      if (chars[pos] == "]") {
        pos <<- pos + 1L
        return(res)
      }
      if (chars[pos] != ",") {
        stop(sprintf("Expected ',' or ']' in JSON array at pos %d.", pos), call. = FALSE)
      }
      pos <<- pos + 1L
    }
  }

  parse_object <- function() {
    pos <<- pos + 1L # consume '{'
    skip_ws()
    res <- list()
    if (pos <= n && chars[pos] == "}") {
      pos <<- pos + 1L
      return(res)
    }
    repeat {
      skip_ws()
      if (pos > n || chars[pos] != "\"") {
        stop(sprintf("Expected object key string at pos %d.", pos), call. = FALSE)
      }
      key <- parse_string()
      skip_ws()
      if (pos > n || chars[pos] != ":") {
        stop(sprintf("Expected ':' after key '%s' at pos %d.", key, pos), call. = FALSE)
      }
      pos <<- pos + 1L
      skip_ws()
      val <- parse_value()
      if (is.null(val)) {
        res[key] <- list(NULL)
      } else {
        res[[key]] <- val
      }
      skip_ws()
      if (pos > n) stop("Unterminated JSON object.", call. = FALSE)
      if (chars[pos] == "}") {
        pos <<- pos + 1L
        return(res)
      }
      if (chars[pos] != ",") {
        stop(sprintf("Expected ',' or '}' in JSON object at pos %d.", pos), call. = FALSE)
      }
      pos <<- pos + 1L
    }
  }

  parse_value <- function() {
    skip_ws()
    if (pos > n) stop("Unexpected end of JSON input.", call. = FALSE)
    ch <- chars[pos]
    if (ch == "{") return(parse_object())
    if (ch == "[") return(parse_array())
    if (ch == "\"") return(parse_string())
    if (ch == "t") {
      pos <<- pos + 4L
      return(TRUE)
    }
    if (ch == "f") {
      pos <<- pos + 5L
      return(FALSE)
    }
    if (ch == "n") {
      pos <<- pos + 4L
      return(NULL)
    }
    parse_number()
  }

  parse_value()
}

.amlgraph_read_json <- function(json_path) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(json_path, simplifyVector = FALSE))
  }
  txt <- paste(readLines(json_path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  .amlgraph_parse_json_base(txt)
}

.amlgraph_write_csv <- function(df, path) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(
      df,
      file = path,
      quote = "auto",
      na = "",
      logical01 = TRUE,
      showProgress = FALSE
    )
  } else {
    utils::write.csv(df, file = path, row.names = FALSE, na = "")
  }
}

.amlgraph_read_csv_headers <- function(path) {
  first_line <- readLines(path, n = 1L, warn = FALSE, encoding = "UTF-8")
  if (length(first_line) == 0L || !nzchar(first_line)) {
    return(character(0L))
  }
  first_line <- sub("^\ufeff", "", first_line)
  trimws(gsub("^\"|\"$", "", strsplit(first_line, ",", fixed = TRUE)[[1L]]))
}

.amlgraph_prepare_input <- function(data, single_col = "amount", default_cols = NULL) {
  if (is.character(data) && length(data) == 1L) {
    p <- path.expand(data)
    if (!file.exists(p)) {
      stop(sprintf("Input CSV file not found: %s", p), call. = FALSE)
    }
    return(list(
      path = normalizePath(p, mustWork = TRUE),
      headers = .amlgraph_read_csv_headers(p),
      n_rows = NA_integer_,
      cleanup = FALSE
    ))
  }

  if (is.data.frame(data)) {
    df <- data
  } else if (is.matrix(data)) {
    df <- as.data.frame(data, stringsAsFactors = FALSE)
    if (!is.null(default_cols) && length(default_cols) == ncol(df)) {
      names(df) <- as.character(default_cols)
    } else if (is.null(colnames(data))) {
      names(df) <- paste0("x", seq_len(ncol(df)) - 1L)
    }
  } else if (is.atomic(data) && is.numeric(data)) {
    df <- stats::setNames(data.frame(as.numeric(data), stringsAsFactors = FALSE), single_col)
  } else {
    stop(
      "Unsupported `data` input. Pass a CSV file path, data.frame, data.table, matrix, or numeric vector.",
      call. = FALSE
    )
  }

  tmp_csv <- tempfile(pattern = "amlgraph_in_", fileext = ".csv")
  .amlgraph_write_csv(df, tmp_csv)
  list(
    path = tmp_csv,
    headers = names(df),
    n_rows = nrow(df),
    cleanup = TRUE
  )
}

.amlgraph_resolve_timestamp <- function(timestamp, headers) {
  if (isFALSE(timestamp)) {
    return(NULL)
  }
  if (is.character(timestamp) && length(timestamp) == 1L && nzchar(timestamp)) {
    return(timestamp)
  }
  for (cand in c("timestamp", "ts", "date", "date_of_payment", "time")) {
    if (cand %in% headers) {
      return(cand)
    }
  }
  NULL
}

.amlgraph_format_seeds <- function(seeds) {
  if (is.null(seeds)) return(NULL)
  if (is.character(seeds)) {
    return(paste(seeds, collapse = ","))
  }
  if (is.numeric(seeds) && !is.null(names(seeds))) {
    parts <- sprintf("%s:%.17g", names(seeds), as.numeric(seeds))
    return(paste(parts, collapse = ","))
  }
  stop(
    "`seeds` must be a character string/vector (e.g. 'acct_0:1.0') or named numeric vector.",
    call. = FALSE
  )
}

.amlgraph_run <- function(subcmd, args, binary = NULL) {
  bin <- amlgraph_find_binary(binary)
  tmp_json <- tempfile(pattern = "amlgraph_out_", fileext = ".json")
  on.exit(unlink(tmp_json), add = TRUE)

  full_args <- c(subcmd, as.character(args), "--output", tmp_json)
  out <- suppressWarnings(system2(bin, args = full_args, stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status")
  if (!is.null(status) && status != 0L) {
    err_txt <- paste(out, collapse = "\n")
    stop(
      sprintf("amlgraph `%s` failed (exit %d): %s", subcmd, status, err_txt),
      call. = FALSE
    )
  }
  if (!file.exists(tmp_json)) {
    stop(sprintf("amlgraph `%s` did not write expected JSON output.", subcmd), call. = FALSE)
  }
  .amlgraph_read_json(tmp_json)
}

# ---------------------------------------------------------------------------
# Tidy Data.Frame Converters
# ---------------------------------------------------------------------------

.amlgraph_num_vec <- function(lst) {
  if (is.null(lst) || length(lst) == 0L) return(numeric(0L))
  vapply(lst, function(v) if (is.null(v)) NA_real_ else as.numeric(v), numeric(1L))
}

.amlgraph_int_vec <- function(lst) {
  if (is.null(lst) || length(lst) == 0L) return(integer(0L))
  vapply(lst, function(v) if (is.null(v)) NA_integer_ else as.integer(v), integer(1L))
}

.amlgraph_chr_vec <- function(lst) {
  if (is.null(lst) || length(lst) == 0L) return(character(0L))
  vapply(lst, function(v) if (is.null(v)) NA_character_ else as.character(v), character(1L))
}

.amlgraph_benford_table_df <- function(tbl) {
  rows <- if (!is.null(tbl$digits)) tbl$digits else tbl$top_z_digits
  if (is.null(rows) || length(rows) == 0L) {
    return(data.frame(
      digit = integer(0L),
      observed_count = integer(0L),
      expected_count = numeric(0L),
      observed_prop = numeric(0L),
      expected_prop = numeric(0L),
      deviation = numeric(0L),
      z_statistic = numeric(0L),
      z_pvalue = numeric(0L),
      stringsAsFactors = FALSE
    ))
  }
  data.frame(
    digit = vapply(rows, function(r) as.integer(r$digit), integer(1L)),
    observed_count = vapply(rows, function(r) as.numeric(r$observed_count), numeric(1L)),
    expected_count = vapply(rows, function(r) as.numeric(r$expected_count), numeric(1L)),
    observed_prop = vapply(rows, function(r) as.numeric(r$observed_prop), numeric(1L)),
    expected_prop = vapply(rows, function(r) as.numeric(r$expected_prop), numeric(1L)),
    deviation = vapply(rows, function(r) as.numeric(r$deviation), numeric(1L)),
    z_statistic = vapply(rows, function(r) as.numeric(r$z_statistic), numeric(1L)),
    z_pvalue = vapply(rows, function(r) as.numeric(r$z_pvalue), numeric(1L)),
    stringsAsFactors = FALSE
  )
}

.amlgraph_parse_benford <- function(obj) {
  d1 <- obj$first_digit
  d2 <- obj$second_digit
  d12 <- obj$first_two_digits
  arc <- obj$mantissa_arc

  summary_df <- data.frame(
    test = c("D1", "D2", "D12"),
    n_valid = as.numeric(c(d1$n_valid, d2$n_valid, d12$n_valid)),
    df = as.integer(c(d1$degrees_of_freedom, d2$degrees_of_freedom, d12$degrees_of_freedom)),
    chi2_stat = as.numeric(c(d1$chi2_stat, d2$chi2_stat, d12$chi2_stat)),
    chi2_pvalue = as.numeric(c(d1$chi2_pvalue, d2$chi2_pvalue, d12$chi2_pvalue)),
    g_stat = as.numeric(c(d1$g_stat, d2$g_stat, d12$g_stat)),
    g_pvalue = as.numeric(c(d1$g_pvalue, d2$g_pvalue, d12$g_pvalue)),
    mad = as.numeric(c(d1$mad, d2$mad, d12$mad)),
    conformity = as.character(c(d1$conformity, d2$conformity, d12$conformity)),
    stringsAsFactors = FALSE
  )

  arc_df <- data.frame(
    l2_stat = as.numeric(arc$l2_stat),
    rayleigh_pvalue = as.numeric(arc$rayleigh_pvalue),
    mean_mantissa = as.numeric(arc$mean_mantissa),
    variance_mantissa = as.numeric(arc$variance_mantissa),
    order_of_magnitude = as.numeric(arc$order_of_magnitude),
    stringsAsFactors = FALSE
  )

  list(
    total_input = as.numeric(obj$total_input),
    used_count = as.numeric(obj$used_count),
    excluded_non_finite = as.numeric(obj$excluded_non_finite),
    excluded_non_positive = as.numeric(obj$excluded_non_positive),
    excluded_below_min = as.numeric(obj$excluded_below_min),
    summary = summary_df,
    mantissa_arc = arc_df,
    first_digit = .amlgraph_benford_table_df(d1),
    second_digit = .amlgraph_benford_table_df(d2),
    first_two_digits = .amlgraph_benford_table_df(d12)
  )
}

.amlgraph_alerts_df <- function(alerts) {
  if (is.null(alerts) || length(alerts) == 0L) {
    return(data.frame(
      account = character(0L),
      vertex = integer(0L),
      tx_count = integer(0L),
      distinct_counterparties = integer(0L),
      total_amount = numeric(0L),
      mean_amount = numeric(0L),
      intensity_score = numeric(0L),
      total_qualifying_edges = integer(0L),
      window_start = numeric(0L),
      window_end = numeric(0L),
      stringsAsFactors = FALSE
    ))
  }
  data.frame(
    account = vapply(alerts, function(a) as.character(a$account), character(1L)),
    vertex = vapply(alerts, function(a) as.integer(a$vertex), integer(1L)),
    tx_count = vapply(alerts, function(a) as.integer(a$tx_count), integer(1L)),
    distinct_counterparties = vapply(alerts, function(a) as.integer(a$distinct_counterparties), integer(1L)),
    total_amount = vapply(alerts, function(a) as.numeric(a$total_amount), numeric(1L)),
    mean_amount = vapply(alerts, function(a) as.numeric(a$mean_amount), numeric(1L)),
    intensity_score = vapply(alerts, function(a) as.numeric(a$intensity_score), numeric(1L)),
    total_qualifying_edges = vapply(alerts, function(a) as.integer(a$total_qualifying_edges), integer(1L)),
    window_start = vapply(alerts, function(a) as.numeric(a$window_start), numeric(1L)),
    window_end = vapply(alerts, function(a) as.numeric(a$window_end), numeric(1L)),
    stringsAsFactors = FALSE
  )
}

.amlgraph_parse_pagerank <- function(obj, account_ids = NULL) {
  summary_df <- data.frame(
    num_vertices = as.integer(obj$num_vertices),
    num_edges = as.integer(obj$num_edges),
    iterations = as.integer(obj$iterations),
    converged = isTRUE(obj$converged),
    residual_l1 = as.numeric(obj$residual_l1),
    error_bound_l1 = as.numeric(obj$error_bound_l1),
    dangling_mass = as.numeric(obj$dangling_mass),
    sum_scores = as.numeric(obj$sum_scores),
    stringsAsFactors = FALSE
  )

  if (!is.null(obj$scores)) {
    sc <- .amlgraph_num_vec(obj$scores)
    v_idx <- seq_len(length(sc)) - 1L
    accts <- if (!is.null(account_ids) && length(account_ids) == length(sc)) {
      .amlgraph_chr_vec(account_ids)
    } else {
      paste0("v_", v_idx)
    }
    scores_df <- data.frame(
      account = accts,
      vertex = as.integer(v_idx),
      score = sc,
      stringsAsFactors = FALSE
    )
    is_full <- TRUE
  } else {
    top_accts <- obj$top_accounts
    if (is.null(top_accts) || length(top_accts) == 0L) {
      scores_df <- data.frame(
        account = character(0L),
        vertex = integer(0L),
        score = numeric(0L),
        stringsAsFactors = FALSE
      )
      is_full <- FALSE
    } else {
      scores_df <- data.frame(
        account = vapply(top_accts, function(a) as.character(a$account), character(1L)),
        vertex = vapply(top_accts, function(a) as.integer(a$vertex), integer(1L)),
        score = vapply(top_accts, function(a) as.numeric(a$score), numeric(1L)),
        stringsAsFactors = FALSE
      )
      is_full <- nrow(scores_df) == as.integer(obj$num_vertices)
      if (is_full) {
        scores_df <- scores_df[order(scores_df$vertex), , drop = FALSE]
        rownames(scores_df) <- NULL
      }
    }
  }

  list(summary = summary_df, scores = scores_df, is_full_vector = is_full)
}

.amlgraph_parse_iforest <- function(obj, account_ids = NULL) {
  threshold <- as.numeric(obj$threshold_used)
  num_rows <- as.integer(obj$num_rows)

  summary_df <- data.frame(
    num_rows = num_rows,
    num_trees = as.integer(obj$num_trees),
    effective_subsample_size = as.integer(obj$effective_subsample_size),
    c_psi = as.numeric(obj$c_psi),
    threshold_used = threshold,
    flagged_count = as.integer(obj$flagged_count),
    mean_score = as.numeric(obj$mean_score),
    std_score = as.numeric(obj$std_score),
    min_score = as.numeric(obj$min_score),
    max_score = as.numeric(obj$max_score),
    stringsAsFactors = FALSE
  )

  top_anoms <- obj$top_anomalies
  if (is.null(top_anoms) || length(top_anoms) == 0L) {
    top_df <- data.frame(
      row = integer(0L),
      score = numeric(0L),
      mean_path_length = numeric(0L),
      flagged = logical(0L),
      stringsAsFactors = FALSE
    )
  } else {
    has_acct <- !is.null(top_anoms[[1L]]$account)
    sc_top <- vapply(top_anoms, function(a) as.numeric(a$score), numeric(1L))
    top_df <- data.frame(
      row = vapply(top_anoms, function(a) as.integer(a$row) + 1L, integer(1L)),
      score = sc_top,
      mean_path_length = vapply(top_anoms, function(a) as.numeric(a$mean_path_length), numeric(1L)),
      flagged = sc_top >= threshold,
      stringsAsFactors = FALSE
    )
    if (has_acct) {
      top_df$account <- vapply(top_anoms, function(a) as.character(a$account), character(1L))
      top_df <- top_df[, c("account", "row", "score", "mean_path_length", "flagged"), drop = FALSE]
    }
  }

  if (!is.null(obj$scores)) {
    sc_full <- .amlgraph_num_vec(obj$scores)
    scores_df <- data.frame(
      row = seq_len(length(sc_full)),
      score = sc_full,
      flagged = sc_full >= threshold,
      stringsAsFactors = FALSE
    )
    if (!is.null(account_ids) && length(account_ids) == length(sc_full)) {
      scores_df$account <- .amlgraph_chr_vec(account_ids)
      scores_df <- scores_df[, c("account", "row", "score", "flagged"), drop = FALSE]
    }
    is_full <- TRUE
  } else if (nrow(top_df) == num_rows && num_rows > 0L) {
    scores_df <- top_df[order(top_df$row), , drop = FALSE]
    rownames(scores_df) <- NULL
    is_full <- TRUE
  } else {
    scores_df <- top_df
    is_full <- FALSE
  }

  list(
    summary = summary_df,
    scores = scores_df,
    top_anomalies = top_df,
    is_full_vector = is_full
  )
}

.amlgraph_counts_df <- function(items, key_col) {
  if (is.null(items) || length(items) == 0L) {
    df <- data.frame(k = integer(0L), count = integer(0L), stringsAsFactors = FALSE)
    names(df)[1L] <- key_col
    return(df)
  }
  df <- data.frame(
    k = vapply(items, function(r) as.integer(r[[key_col]]), integer(1L)),
    count = vapply(items, function(r) as.numeric(r$count), numeric(1L)),
    stringsAsFactors = FALSE
  )
  names(df)[1L] <- key_col
  df
}

# ---------------------------------------------------------------------------
# Public R API
# ---------------------------------------------------------------------------

#' Return `amlgraph` binary version metadata.
amlgraph_version <- function(binary = NULL) {
  .amlgraph_run("version", character(0L), binary = binary)
}

#' Run Benford's Law D1/D2/D12 chi-square, MAD, Z-stats, and Mantissa Arc Test.
amlgraph_benford <- function(
  data,
  column = "amount",
  min_value = NULL,
  use_abs = FALSE,
  threads = 0L,
  full_digits = TRUE,
  binary = NULL
) {
  inp <- .amlgraph_prepare_input(data, single_col = column)
  if (inp$cleanup) on.exit(unlink(inp$path), add = TRUE)

  target_col <- if (column %in% inp$headers) column else inp$headers[1L]
  args <- c("--input", inp$path, "--column", target_col, "--threads", as.character(as.integer(threads)))

  if (isTRUE(full_digits) && is.null(min_value) && !isTRUE(use_abs)) {
    raw <- .amlgraph_run("parity", args, binary = binary)
    res <- .amlgraph_parse_benford(raw$benford)
  } else {
    if (!is.null(min_value)) args <- c(args, "--min-value", sprintf("%.17g", as.numeric(min_value)))
    if (isTRUE(use_abs)) args <- c(args, "--abs")
    raw <- .amlgraph_run("benford", args, binary = binary)
    res <- .amlgraph_parse_benford(raw)
  }
  res$raw <- raw
  res
}

#' Detect exact O(V + E) fan-in and fan-out structuring (smurfing) alerts.
amlgraph_structuring <- function(
  data,
  src = "src",
  dst = "dst",
  amount = "amount",
  timestamp = NULL,
  min_amount = NULL,
  max_amount = NULL,
  window = NULL,
  min_tx = NULL,
  min_cp = NULL,
  top = 100L,
  threads = 0L,
  binary = NULL
) {
  inp <- .amlgraph_prepare_input(data)
  if (inp$cleanup) on.exit(unlink(inp$path), add = TRUE)

  args <- c(
    "--input", inp$path,
    "--src", src,
    "--dst", dst,
    "--amount", amount,
    "--top", as.character(as.integer(top)),
    "--threads", as.character(as.integer(threads))
  )
  ts_col <- .amlgraph_resolve_timestamp(timestamp, inp$headers)
  if (!is.null(ts_col)) args <- c(args, "--timestamp", ts_col)
  if (!is.null(min_amount)) args <- c(args, "--min-amount", sprintf("%.17g", as.numeric(min_amount)))
  if (!is.null(max_amount)) args <- c(args, "--max-amount", sprintf("%.17g", as.numeric(max_amount)))
  if (!is.null(window)) args <- c(args, "--window", as.character(as.integer(window)))
  if (!is.null(min_tx)) args <- c(args, "--min-tx", as.character(as.integer(min_tx)))
  if (!is.null(min_cp)) args <- c(args, "--min-cp", as.character(as.integer(min_cp)))

  raw <- .amlgraph_run("structuring", args, binary = binary)
  list(
    summary = data.frame(
      num_vertices = as.integer(raw$num_vertices),
      num_edges = as.integer(raw$num_edges),
      total_band_edges_scanned = as.integer(raw$total_band_edges_scanned),
      fan_in_count = as.integer(raw$fan_in_count),
      fan_out_count = as.integer(raw$fan_out_count),
      stringsAsFactors = FALSE
    ),
    fan_in = .amlgraph_alerts_df(raw$top_fan_in),
    fan_out = .amlgraph_alerts_df(raw$top_fan_out),
    raw = raw
  )
}

#' Enumerate bounded-length elementary cycles and temporal layering chains.
amlgraph_motifs <- function(
  data,
  src = "src",
  dst = "dst",
  amount = "amount",
  timestamp = NULL,
  mode = "topological",
  max_length = 4L,
  max_hops = 6L,
  max_results = NULL,
  threads = 0L,
  binary = NULL
) {
  inp <- .amlgraph_prepare_input(data)
  if (inp$cleanup) on.exit(unlink(inp$path), add = TRUE)

  args <- c(
    "--input", inp$path,
    "--src", src,
    "--dst", dst,
    "--amount", amount,
    "--mode", mode,
    "--max-length", as.character(as.integer(max_length)),
    "--max-hops", as.character(as.integer(max_hops)),
    "--threads", as.character(as.integer(threads))
  )
  ts_col <- .amlgraph_resolve_timestamp(timestamp, inp$headers)
  if (!is.null(ts_col)) args <- c(args, "--timestamp", ts_col)
  if (!is.null(max_results)) args <- c(args, "--max-results", as.character(as.integer(max_results)))

  raw <- .amlgraph_run("motifs", args, binary = binary)
  list(
    summary = data.frame(
      total_cycles = as.integer(raw$total_cycles),
      cycles_truncated = isTRUE(raw$cycles_truncated),
      total_layering_chains = as.integer(raw$total_layering_chains),
      layering_truncated = isTRUE(raw$layering_truncated),
      stringsAsFactors = FALSE
    ),
    cycles_by_length = .amlgraph_counts_df(raw$cycles_by_length, "length"),
    layering_by_hops = .amlgraph_counts_df(raw$layering_by_hops, "hops"),
    raw = raw
  )
}

#' Compute global sparse PageRank on a directed weighted payment multigraph.
amlgraph_pagerank <- function(
  data,
  src = "src",
  dst = "dst",
  amount = "amount",
  timestamp = NULL,
  damping = 0.85,
  tol = 1e-12,
  weights = "amount",
  top = NULL,
  threads = 0L,
  binary = NULL
) {
  inp <- .amlgraph_prepare_input(data)
  if (inp$cleanup) on.exit(unlink(inp$path), add = TRUE)

  top_arg <- if (is.null(top)) 10000000L else as.integer(top)
  args <- c(
    "--input", inp$path,
    "--src", src,
    "--dst", dst,
    "--amount", amount,
    "--damping", sprintf("%.17g", as.numeric(damping)),
    "--tol", sprintf("%.17g", as.numeric(tol)),
    "--weights", weights,
    "--top", as.character(top_arg),
    "--threads", as.character(as.integer(threads))
  )
  ts_col <- .amlgraph_resolve_timestamp(timestamp, inp$headers)
  if (!is.null(ts_col)) args <- c(args, "--timestamp", ts_col)

  raw <- .amlgraph_run("pagerank", args, binary = binary)
  res <- .amlgraph_parse_pagerank(raw)
  res$raw <- raw
  res
}

#' Propagate Personalized PageRank (PPR) risk from flagged seed accounts.
amlgraph_ppr <- function(
  data,
  seeds,
  src = "src",
  dst = "dst",
  amount = "amount",
  timestamp = NULL,
  damping = 0.85,
  tol = 1e-12,
  weights = "amount",
  dangling = "personalization",
  top = NULL,
  threads = 0L,
  binary = NULL
) {
  inp <- .amlgraph_prepare_input(data)
  if (inp$cleanup) on.exit(unlink(inp$path), add = TRUE)

  top_arg <- if (is.null(top)) 10000000L else as.integer(top)
  args <- c(
    "--input", inp$path,
    "--seeds", .amlgraph_format_seeds(seeds),
    "--src", src,
    "--dst", dst,
    "--amount", amount,
    "--damping", sprintf("%.17g", as.numeric(damping)),
    "--tol", sprintf("%.17g", as.numeric(tol)),
    "--weights", weights,
    "--dangling", dangling,
    "--top", as.character(top_arg),
    "--threads", as.character(as.integer(threads))
  )
  ts_col <- .amlgraph_resolve_timestamp(timestamp, inp$headers)
  if (!is.null(ts_col)) args <- c(args, "--timestamp", ts_col)

  raw <- .amlgraph_run("ppr", args, binary = binary)
  res <- .amlgraph_parse_pagerank(raw)
  res$raw <- raw
  res
}

#' Score tabular features with multi-threaded Liu-Ting-Zhou (2008) Isolation Forest.
amlgraph_iforest <- function(
  data,
  columns = NULL,
  trees = 200L,
  subsample = 256L,
  seed = NULL,
  contamination = NULL,
  exact_harmonic = FALSE,
  top = NULL,
  threads = 0L,
  binary = NULL
) {
  inp <- .amlgraph_prepare_input(data, default_cols = columns)
  if (inp$cleanup) on.exit(unlink(inp$path), add = TRUE)

  selected <- if (!is.null(columns)) as.character(columns) else inp$headers
  if (length(selected) == 0L) {
    stop("No feature columns available for Isolation Forest.", call. = FALSE)
  }
  top_arg <- if (is.null(top)) {
    if (!is.na(inp$n_rows)) as.integer(inp$n_rows) else 10000000L
  } else {
    as.integer(top)
  }

  args <- c(
    "--input", inp$path,
    "--columns", paste(selected, collapse = ","),
    "--trees", as.character(as.integer(trees)),
    "--subsample", as.character(as.integer(subsample)),
    "--top", as.character(top_arg),
    "--threads", as.character(as.integer(threads))
  )
  if (!is.null(seed)) args <- c(args, "--seed", sprintf("%.0f", as.numeric(seed)))
  if (!is.null(contamination)) {
    args <- c(args, "--contamination", sprintf("%.17g", as.numeric(contamination)))
  }
  if (isTRUE(exact_harmonic)) args <- c(args, "--exact-harmonic")

  raw <- .amlgraph_run("iforest", args, binary = binary)
  res <- .amlgraph_parse_iforest(raw)
  res$raw <- raw
  res
}

#' Run 16-feature Weber et al. (2019) graph feature extraction + Isolation Forest.
amlgraph_pipeline <- function(
  data,
  src = "src",
  dst = "dst",
  amount = "amount",
  timestamp = NULL,
  seeds = NULL,
  trees = 200L,
  standardize = FALSE,
  top = NULL,
  threads = 0L,
  binary = NULL
) {
  inp <- .amlgraph_prepare_input(data)
  if (inp$cleanup) on.exit(unlink(inp$path), add = TRUE)

  top_arg <- if (is.null(top)) 10000000L else as.integer(top)
  args <- c(
    "--input", inp$path,
    "--src", src,
    "--dst", dst,
    "--amount", amount,
    "--trees", as.character(as.integer(trees)),
    "--top", as.character(top_arg),
    "--threads", as.character(as.integer(threads))
  )
  ts_col <- .amlgraph_resolve_timestamp(timestamp, inp$headers)
  if (!is.null(ts_col)) args <- c(args, "--timestamp", ts_col)
  if (!is.null(seeds)) args <- c(args, "--seeds", .amlgraph_format_seeds(seeds))
  if (isTRUE(standardize)) args <- c(args, "--standardize")

  raw <- .amlgraph_run("pipeline", args, binary = binary)
  items <- raw$top_anomalous_accounts
  accts_df <- if (is.null(items) || length(items) == 0L) {
    data.frame(
      account = character(0L),
      vertex = integer(0L),
      anomaly_score = numeric(0L),
      mean_path_length = numeric(0L),
      stringsAsFactors = FALSE
    )
  } else {
    data.frame(
      account = vapply(items, function(r) as.character(r$account), character(1L)),
      vertex = vapply(items, function(r) as.integer(r$vertex), integer(1L)),
      anomaly_score = vapply(items, function(r) as.numeric(r$anomaly_score), numeric(1L)),
      mean_path_length = vapply(items, function(r) as.numeric(r$mean_path_length), numeric(1L)),
      stringsAsFactors = FALSE
    )
  }

  list(
    summary = data.frame(
      num_accounts = as.integer(raw$num_accounts),
      num_transactions = as.integer(raw$num_transactions),
      num_features = as.integer(raw$num_features),
      flagged_accounts = as.integer(raw$flagged_accounts),
      stringsAsFactors = FALSE
    ),
    accounts = accts_df,
    raw = raw
  )
}

#' Run the full AML estimator suite (`estimate` or `parity` with full vectors).
amlgraph_estimate <- function(
  data,
  src = NULL,
  dst = NULL,
  amount = NULL,
  timestamp = NULL,
  column = NULL,
  seeds = NULL,
  trees = 200L,
  damping = 0.85,
  tol = 1e-12,
  weights = "amount",
  dangling = "personalization",
  max_length = 4L,
  max_hops = 6L,
  max_results = NULL,
  seed = NULL,
  standardize = FALSE,
  top = 10L,
  threads = 0L,
  full_vectors = FALSE,
  binary = NULL
) {
  inp <- .amlgraph_prepare_input(data, single_col = if (is.null(column)) "amount" else column)
  if (inp$cleanup) on.exit(unlink(inp$path), add = TRUE)

  subcmd <- if (isTRUE(full_vectors)) "parity" else "estimate"
  args <- c(
    "--input", inp$path,
    "--trees", as.character(as.integer(trees)),
    "--damping", sprintf("%.17g", as.numeric(damping)),
    "--tol", sprintf("%.17g", as.numeric(tol)),
    "--weights", weights,
    "--dangling", dangling,
    "--max-length", as.character(as.integer(max_length)),
    "--max-hops", as.character(as.integer(max_hops)),
    "--threads", as.character(as.integer(threads))
  )
  if (!isTRUE(full_vectors)) {
    args <- c(args, "--top", as.character(as.integer(top)))
    if (!is.null(max_results)) {
      args <- c(args, "--max-results", as.character(as.integer(max_results)))
    }
    if (isTRUE(standardize)) args <- c(args, "--standardize")
  }
  if (!is.null(src)) args <- c(args, "--src", src)
  if (!is.null(dst)) args <- c(args, "--dst", dst)
  if (!is.null(amount)) args <- c(args, "--amount", amount)
  if (!is.null(timestamp)) args <- c(args, "--timestamp", timestamp)
  if (!is.null(column)) args <- c(args, "--column", column)
  if (!is.null(seeds)) args <- c(args, "--seeds", .amlgraph_format_seeds(seeds))
  if (!is.null(seed)) args <- c(args, "--seed", sprintf("%.0f", as.numeric(seed)))

  raw <- .amlgraph_run(subcmd, args, binary = binary)

  gs_df <- if (!is.null(raw$graph_summary)) {
    gs <- raw$graph_summary
    data.frame(
      num_vertices = as.integer(gs$num_vertices),
      num_edges = as.integer(gs$num_edges),
      num_dangling = as.integer(gs$num_dangling),
      num_self_loops = as.integer(gs$num_self_loops),
      total_volume = as.numeric(gs$total_volume),
      min_timestamp = if (is.null(gs$min_timestamp)) NA_real_ else as.numeric(gs$min_timestamp),
      max_timestamp = if (is.null(gs$max_timestamp)) NA_real_ else as.numeric(gs$max_timestamp),
      stringsAsFactors = FALSE
    )
  } else {
    NULL
  }

  acct_ids <- raw$account_ids
  benford_res <- .amlgraph_parse_benford(raw$benford)

  struct_res <- if (!is.null(raw$structuring)) {
    st <- raw$structuring
    list(
      summary = data.frame(
        total_band_edges_scanned = as.integer(st$total_band_edges_scanned),
        fan_in_count = as.integer(st$fan_in_count),
        fan_out_count = as.integer(st$fan_out_count),
        stringsAsFactors = FALSE
      ),
      fan_in = .amlgraph_alerts_df(if (!is.null(st$fan_in_alerts)) st$fan_in_alerts else st$top_fan_in),
      fan_out = .amlgraph_alerts_df(if (!is.null(st$fan_out_alerts)) st$fan_out_alerts else st$top_fan_out)
    )
  } else {
    NULL
  }

  motifs_res <- if (!is.null(raw$motifs)) {
    mo <- raw$motifs
    topo <- mo$topological_cycles
    lay <- mo$layering_chains
    temp <- mo$temporal_cycles
    list(
      topological_cycles = list(
        total_cycles = as.integer(topo$total_cycles),
        truncated = isTRUE(topo$truncated),
        by_length = .amlgraph_counts_df(topo$count_by_length, "length")
      ),
      temporal_cycles = if (!is.null(temp)) {
        list(
          total_cycles = as.integer(temp$total_cycles),
          truncated = isTRUE(temp$truncated),
          by_length = .amlgraph_counts_df(temp$count_by_length, "length")
        )
      } else {
        NULL
      },
      layering_chains = list(
        total_chains = as.integer(lay$total_chains),
        truncated = isTRUE(lay$truncated),
        by_hops = .amlgraph_counts_df(lay$count_by_hops, "hops")
      )
    )
  } else {
    NULL
  }

  pr_res <- if (!is.null(raw$pagerank)) .amlgraph_parse_pagerank(raw$pagerank, acct_ids) else NULL
  ppr_res <- if (!is.null(raw$ppr)) {
    sd_list <- raw$ppr$seed_accounts
    seeds_df <- if (is.null(sd_list) || length(sd_list) == 0L) {
      data.frame(account = character(0L), vertex = integer(0L), weight = numeric(0L), stringsAsFactors = FALSE)
    } else {
      data.frame(
        account = vapply(sd_list, function(s) as.character(s$account), character(1L)),
        vertex = vapply(sd_list, function(s) as.integer(s$vertex), integer(1L)),
        weight = vapply(sd_list, function(s) as.numeric(s$weight), numeric(1L)),
        stringsAsFactors = FALSE
      )
    }
    parsed <- .amlgraph_parse_pagerank(raw$ppr$result, acct_ids)
    parsed$seeds <- seeds_df
    parsed
  } else {
    NULL
  }

  if_res <- if (!is.null(raw$iforest)) .amlgraph_parse_iforest(raw$iforest, acct_ids) else NULL

  # Unified account-level data.frame ready for regressions/plots when full vectors exist.
  accounts_df <- NULL
  if (!is.null(acct_ids) && !is.null(pr_res) && !is.null(ppr_res) && !is.null(if_res) &&
      isTRUE(pr_res$is_full_vector) && isTRUE(ppr_res$is_full_vector) && isTRUE(if_res$is_full_vector)) {
    accounts_df <- data.frame(
      account = pr_res$scores$account,
      vertex = pr_res$scores$vertex,
      pagerank = pr_res$scores$score,
      ppr = ppr_res$scores$score,
      anomaly_score = if_res$scores$score,
      flagged = if_res$scores$flagged,
      stringsAsFactors = FALSE
    )
  }

  timings_vec <- vapply(raw$timings_ms, as.numeric, numeric(1L))
  res <- list(
    command = as.character(raw$command),
    dataset_mode = as.character(raw$dataset_mode),
    threads_effective = as.integer(raw$threads_effective),
    elapsed_ms = as.numeric(raw$elapsed_ms),
    load_ms = as.numeric(raw$load_ms),
    timings_ms = timings_vec,
    graph_summary = gs_df,
    benford = benford_res,
    structuring = struct_res,
    motifs = motifs_res,
    pagerank = pr_res,
    ppr = ppr_res,
    iforest = if_res,
    accounts = accounts_df,
    raw = raw
  )
  class(res) <- "amlgraph_result"
  res
}

#' Convenience alias for `amlgraph_estimate()`.
amlgraph <- amlgraph_estimate

#' S3 print method for `amlgraph_result`.
print.amlgraph_result <- function(x, ...) {
  cat(sprintf(
    "<amlgraph_result> mode=%s | threads=%d | elapsed=%.2f ms\n",
    x$dataset_mode, x$threads_effective, x$elapsed_ms
  ))
  if (!is.null(x$graph_summary)) {
    gs <- x$graph_summary
    cat(sprintf(
      "  Graph:       V=%d, E=%d, volume=%.2f\n",
      gs$num_vertices, gs$num_edges, gs$total_volume
    ))
  }
  if (!is.null(x$benford)) {
    d1 <- x$benford$summary[1L, ]
    cat(sprintf(
      "  Benford D1:  chi2=%.3f (p=%.3e) | MAD=%.6f [%s]\n",
      d1$chi2_stat, d1$chi2_pvalue, d1$mad, d1$conformity
    ))
  }
  if (!is.null(x$structuring)) {
    st <- x$structuring$summary
    cat(sprintf(
      "  Structuring: fan_in=%d, fan_out=%d (band edges=%d)\n",
      st$fan_in_count, st$fan_out_count, st$total_band_edges_scanned
    ))
  }
  if (!is.null(x$motifs)) {
    cat(sprintf(
      "  Motifs:      topo_cycles=%d | layering_chains=%d\n",
      x$motifs$topological_cycles$total_cycles,
      x$motifs$layering_chains$total_chains
    ))
  }
  if (!is.null(x$pagerank)) {
    pr <- x$pagerank$summary
    cat(sprintf(
      "  PageRank:    iters=%d | converged=%s | residual_l1=%.3e\n",
      pr$iterations, pr$converged, pr$residual_l1
    ))
  }
  if (!is.null(x$iforest)) {
    ifr <- x$iforest$summary
    cat(sprintf(
      "  iForest:     rows=%d | trees=%d | flagged=%d | mean=%.4f\n",
      ifr$num_rows, ifr$num_trees, ifr$flagged_count, ifr$mean_score
    ))
  }
  invisible(x)
}
