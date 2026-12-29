*! version 0.1.0  29dec2026
*! Zero-dependency Stata wrapper for the pure-Rust `amlgraph` CLI binary.
*!
*! Marshals active Stata data via `export delimited` to a temporary CSV (or
*! reads an existing CSV via `using()`), invokes the compiled `amlgraph` binary
*! via `shell`, parses RFC-8259 JSON in pure built-in Mata (zero SSC packages),
*! and stores all results in BOTH `e()` and `r()` scalars, macros, and matrices.
*!
*! Quick Examples:
*!   adopath ++ "wrappers/stata"
*!   amlgraph, using("benchmarks/data/parity.csv") threads(4)
*!   ereturn list
*!   return list
*!
*!   import delimited "benchmarks/data/parity.csv", clear
*!   amlgraph src dst amount timestamp, subcmd(pagerank) damping(0.85)
*!   amlgraph amount, subcmd(benford)
*!   amlgraph amount timestamp, subcmd(iforest) trees(100) gen(anom_score)

program define amlgraph, eclass
    version 16.0

    syntax [varlist(default=none)] [if] [in] [, ///
        SUBcmd(string) ///
        SRC(varname) ///
        DST(varname) ///
        AMount(varname) ///
        TIMEStamp(varname) ///
        COLumn(varname) ///
        SEEDs(string) ///
        TREEs(integer 200) ///
        SUBsample(integer 256) ///
        SEED(string) ///
        CONTAMination(real -1) ///
        DAMPing(real 0.85) ///
        TOL(real 1e-12) ///
        WEIGHTs(string) ///
        DANGling(string) ///
        MODE(string) ///
        MAXLength(integer 4) ///
        MAXHops(integer 6) ///
        MAXResults(integer 0) ///
        MINAmount(real -1) ///
        MAXAmount(real -1) ///
        WINdow(integer -1) ///
        MINTx(integer -1) ///
        MINCp(integer -1) ///
        MINValue(real -1) ///
        ABS ///
        STANDardize ///
        EXACTHarmonic ///
        FULLvectors ///
        TOP(integer 10) ///
        THREADs(integer 0) ///
        BINary(string) ///
        USing(string) ///
        GENerate(name) ///
        REPlace ///
        QUIetly ]

    local cmdline `"amlgraph `0'"'

    * -----------------------------------------------------------------------
    * 1. Normalize & validate subcommand
    * -----------------------------------------------------------------------
    if `"`subcmd'"' == "" {
        if "`fullvectors'" != "" {
            local subcmd "parity"
        }
        else {
            local subcmd "estimate"
        }
    }
    local subcmd = lower(trim(`"`subcmd'"'))
    if !inlist("`subcmd'", "estimate", "parity", "benford", "structuring", ///
               "motifs", "pagerank", "ppr", "iforest", "pipeline") {
        di as error `"amlgraph: unknown subcmd(`subcmd'). Expected estimate, parity, benford, structuring, motifs, pagerank, ppr, iforest, or pipeline."'
        exit 198
    }

    if "`generate'" != "" {
        if "`subcmd'" != "iforest" {
            di as error "amlgraph: generate() is supported with subcmd(iforest)."
            exit 198
        }
        if `"`using'"' != "" {
            di as error "amlgraph: generate() requires active Stata variables rather than using()."
            exit 198
        }
        if "`replace'" != "" {
            capture drop `generate'
        }
        confirm new variable `generate'
    }

    * -----------------------------------------------------------------------
    * 2. Locate compiled Rust `amlgraph` binary
    * -----------------------------------------------------------------------
    _amlgraph_find_bin `"`binary'"'
    local bin_path `"`r(binary)'"'

    * -----------------------------------------------------------------------
    * 3. Prepare input CSV (zero-copy if using(), else temporary export)
    * -----------------------------------------------------------------------
    tempfile tmp_base
    local csv_path  `"`tmp_base'.csv"'
    local json_path `"`tmp_base'.json"'
    local log_path  `"`tmp_base'.log"'
    local cleanup_csv = 0
    local n_obs = 0

    local use_src `"`src'"'
    local use_dst `"`dst'"'
    local use_amt `"`amount'"'
    local use_ts  `"`timestamp'"'
    local use_col `"`column'"'
    local iforest_cols ""

    if `"`using'"' != "" {
        capture confirm file `"`using'"'
        if _rc != 0 {
            di as error `"amlgraph: input CSV file not found: `using'"'
            exit 601
        }
        local input_csv `"`using'"'
        if "`subcmd'" == "iforest" & "`varlist'" != "" {
            local iforest_cols : subinstr local varlist " " ",", all
        }
    }
    else {
        if _N == 0 {
            di as error "amlgraph: no observations in memory; load data or specify using(filepath)."
            exit 2000
        }

        tempvar touse
        mark `touse' `if' `in'

        local nvars : word count `varlist'
        local export_vars ""

        if "`subcmd'" == "benford" {
            if "`use_col'" == "" {
                if `nvars' >= 1 {
                    local use_col : word 1 of `varlist'
                }
                else {
                    di as error "amlgraph: subcmd(benford) requires a variable name or column()."
                    exit 198
                }
            }
            markout `touse' `use_col'
            local export_vars "`use_col'"
        }
        else if "`subcmd'" == "iforest" {
            if `nvars' < 1 {
                di as error "amlgraph: subcmd(iforest) requires at least one numeric variable."
                exit 198
            }
            markout `touse' `varlist'
            local export_vars "`varlist'"
            local iforest_cols : subinstr local varlist " " ",", all
        }
        else {
            * Graph or unified estimate/parity subcommand
            if `nvars' == 1 & inlist("`subcmd'", "estimate", "parity") & "`use_src'" == "" {
                local use_col : word 1 of `varlist'
                markout `touse' `use_col'
                local export_vars "`use_col'"
            }
            else {
                if "`use_src'" == "" & `nvars' >= 1 local use_src : word 1 of `varlist'
                if "`use_dst'" == "" & `nvars' >= 2 local use_dst : word 2 of `varlist'
                if "`use_amt'" == "" & `nvars' >= 3 local use_amt : word 3 of `varlist'
                if "`use_ts'"  == "" & `nvars' >= 4 local use_ts  : word 4 of `varlist'

                if "`use_src'" == "" {
                    capture confirm variable src
                    if _rc == 0 local use_src "src"
                }
                if "`use_dst'" == "" {
                    capture confirm variable dst
                    if _rc == 0 local use_dst "dst"
                }
                if "`use_amt'" == "" {
                    capture confirm variable amount
                    if _rc == 0 local use_amt "amount"
                }
                if "`use_ts'" == "" {
                    capture confirm variable timestamp
                    if _rc == 0 local use_ts "timestamp"
                }

                if "`use_src'" != "" & "`use_dst'" != "" & "`use_amt'" != "" {
                    local export_vars "`use_src' `use_dst' `use_amt' `use_ts'"
                }
                else if `nvars' >= 1 {
                    local export_vars "`varlist'"
                }
                else {
                    di as error "amlgraph: specify transaction variables (src dst amount [timestamp]) or using(filepath)."
                    exit 198
                }
            }
        }

        quietly count if `touse'
        local n_obs = r(N)
        if `n_obs' == 0 {
            di as error "amlgraph: no valid observations after if/in and missing-value filtering."
            exit 2000
        }

        quietly export delimited `export_vars' if `touse' using `"`csv_path'"', replace
        local input_csv `"`csv_path'"'
        local cleanup_csv = 1
    }

    * -----------------------------------------------------------------------
    * 4. Assemble CLI flags for selected subcommand
    * -----------------------------------------------------------------------
    local cli_args `"--input "`input_csv'" --output "`json_path'" --threads `threads'"'

    if inlist("`subcmd'", "estimate", "parity") {
        local cli_args `"`cli_args' --trees `trees' --damping `damping' --tol `tol' --max-length `maxlength' --max-hops `maxhops'"'
        if "`weights'" != ""  local cli_args `"`cli_args' --weights `weights'"'
        if "`dangling'" != "" local cli_args `"`cli_args' --dangling `dangling'"'
        if "`use_src'" != ""  local cli_args `"`cli_args' --src `use_src'"'
        if "`use_dst'" != ""  local cli_args `"`cli_args' --dst `use_dst'"'
        if "`use_amt'" != ""  local cli_args `"`cli_args' --amount `use_amt'"'
        if "`use_ts'"  != ""  local cli_args `"`cli_args' --timestamp `use_ts'"'
        if "`use_col'" != ""  local cli_args `"`cli_args' --column `use_col'"'
        if `"`seeds'"' != ""  local cli_args `"`cli_args' --seeds "`seeds'""'
        if `"`seed'"'  != ""  local cli_args `"`cli_args' --seed `seed'"'
        if "`subcmd'" == "estimate" {
            local cli_args `"`cli_args' --top `top'"'
            if `maxresults' > 0     local cli_args `"`cli_args' --max-results `maxresults'"'
            if "`standardize'" != "" local cli_args `"`cli_args' --standardize"'
        }
    }
    else if "`subcmd'" == "benford" {
        if "`use_col'" == "" local use_col "amount"
        local cli_args `"`cli_args' --column `use_col'"'
        if `minvalue' >= 0 local cli_args `"`cli_args' --min-value `minvalue'"'
        if "`abs'" != ""   local cli_args `"`cli_args' --abs"'
    }
    else if "`subcmd'" == "structuring" {
        if "`use_src'" != "" local cli_args `"`cli_args' --src `use_src'"'
        if "`use_dst'" != "" local cli_args `"`cli_args' --dst `use_dst'"'
        if "`use_amt'" != "" local cli_args `"`cli_args' --amount `use_amt'"'
        if "`use_ts'"  != "" local cli_args `"`cli_args' --timestamp `use_ts'"'
        if `minamount' >= 0  local cli_args `"`cli_args' --min-amount `minamount'"'
        if `maxamount' >= 0  local cli_args `"`cli_args' --max-amount `maxamount'"'
        if `window'    >= 0  local cli_args `"`cli_args' --window `window'"'
        if `mintx'     >= 0  local cli_args `"`cli_args' --min-tx `mintx'"'
        if `mincp'     >= 0  local cli_args `"`cli_args' --min-cp `mincp'"'
        local cli_args `"`cli_args' --top `top'"'
    }
    else if "`subcmd'" == "motifs" {
        if "`use_src'" != "" local cli_args `"`cli_args' --src `use_src'"'
        if "`use_dst'" != "" local cli_args `"`cli_args' --dst `use_dst'"'
        if "`use_amt'" != "" local cli_args `"`cli_args' --amount `use_amt'"'
        if "`use_ts'"  != "" local cli_args `"`cli_args' --timestamp `use_ts'"'
        if "`mode'"    != "" local cli_args `"`cli_args' --mode `mode'"'
        local cli_args `"`cli_args' --max-length `maxlength' --max-hops `maxhops'"'
        if `maxresults' > 0 local cli_args `"`cli_args' --max-results `maxresults'"'
    }
    else if "`subcmd'" == "pagerank" {
        if "`use_src'" != "" local cli_args `"`cli_args' --src `use_src'"'
        if "`use_dst'" != "" local cli_args `"`cli_args' --dst `use_dst'"'
        if "`use_amt'" != "" local cli_args `"`cli_args' --amount `use_amt'"'
        if "`use_ts'"  != "" local cli_args `"`cli_args' --timestamp `use_ts'"'
        local cli_args `"`cli_args' --damping `damping' --tol `tol' --top `top'"'
        if "`weights'" != "" local cli_args `"`cli_args' --weights `weights'"'
    }
    else if "`subcmd'" == "ppr" {
        if `"`seeds'"' == "" {
            if `cleanup_csv' capture erase `"`csv_path'"'
            di as error "amlgraph: subcmd(ppr) requires seeds()."
            exit 198
        }
        if "`use_src'" != "" local cli_args `"`cli_args' --src `use_src'"'
        if "`use_dst'" != "" local cli_args `"`cli_args' --dst `use_dst'"'
        if "`use_amt'" != "" local cli_args `"`cli_args' --amount `use_amt'"'
        if "`use_ts'"  != "" local cli_args `"`cli_args' --timestamp `use_ts'"'
        local cli_args `"`cli_args' --seeds "`seeds'" --damping `damping' --tol `tol' --top `top'"'
        if "`weights'"  != "" local cli_args `"`cli_args' --weights `weights'"'
        if "`dangling'" != "" local cli_args `"`cli_args' --dangling `dangling'"'
    }
    else if "`subcmd'" == "iforest" {
        if `"`iforest_cols'"' == "" {
            if `cleanup_csv' capture erase `"`csv_path'"'
            di as error "amlgraph: subcmd(iforest) requires variable list for --columns."
            exit 198
        }
        local eff_top = `top'
        if "`generate'" != "" local eff_top = `n_obs'
        local cli_args `"`cli_args' --columns `iforest_cols' --trees `trees' --subsample `subsample' --top `eff_top'"'
        if `"`seed'"' != ""          local cli_args `"`cli_args' --seed `seed'"'
        if `contamination' > 0       local cli_args `"`cli_args' --contamination `contamination'"'
        if "`exactharmonic'" != ""   local cli_args `"`cli_args' --exact-harmonic"'
    }
    else if "`subcmd'" == "pipeline" {
        if "`use_src'" != "" local cli_args `"`cli_args' --src `use_src'"'
        if "`use_dst'" != "" local cli_args `"`cli_args' --dst `use_dst'"'
        if "`use_amt'" != "" local cli_args `"`cli_args' --amount `use_amt'"'
        if "`use_ts'"  != "" local cli_args `"`cli_args' --timestamp `use_ts'"'
        local cli_args `"`cli_args' --trees `trees' --top `top'"'
        if `"`seeds'"' != ""     local cli_args `"`cli_args' --seeds "`seeds'""'
        if "`standardize'" != "" local cli_args `"`cli_args' --standardize"'
    }

    * -----------------------------------------------------------------------
    * 5. Execute compiled Rust binary via `shell`
    * -----------------------------------------------------------------------
    local sh_cmd `""`bin_path'" `subcmd' `cli_args' > "`log_path'" 2>&1"'
    quietly shell `sh_cmd'

    capture confirm file `"`json_path'"'
    local json_ok = (_rc == 0)
    if !`json_ok' {
        di as error `"amlgraph: Rust binary execution failed (`subcmd')."'
        di as error `"  Binary: `bin_path'"'
        capture confirm file `"`log_path'"'
        if _rc == 0 {
            di as error "  CLI output:"
            type `"`log_path'"'
        }
        if `cleanup_csv' capture erase `"`csv_path'"'
        capture erase `"`log_path'"'
        exit 198
    }

    * -----------------------------------------------------------------------
    * 6. Parse JSON in pure Mata & populate e() (and optional generated var)
    * -----------------------------------------------------------------------
    ereturn clear
    ereturn local cmd "amlgraph"
    ereturn local subcmd "`subcmd'"
    ereturn local cmdline `"`cmdline'"'
    ereturn local binary `"`bin_path'"'
    if `n_obs' > 0 {
        ereturn scalar N = `n_obs'
    }

    if "`generate'" != "" {
        quietly gen double `generate' = .
    }

    local touse_arg = cond("`generate'" != "", "`touse'", "")
    mata: _ag_load_and_store(`"`json_path'"', "`subcmd'", "`generate'", "`touse_arg'")

    * Clean up all temporary files before displaying output
    if `cleanup_csv' capture erase `"`csv_path'"'
    capture erase `"`json_path'"'
    capture erase `"`log_path'"'

    * Mirror all e() scalars, macros, and matrices into r() as well
    _amlgraph_mirror_r

    * -----------------------------------------------------------------------
    * 7. Concise Stata-style summary output
    * -----------------------------------------------------------------------
    if "`quietly'" == "" {
        _amlgraph_display "`subcmd'" "`generate'"
    }
end

* ===========================================================================
* Helper: Mirror e() into r() without disturbing e()
* ===========================================================================
program define _amlgraph_mirror_r, rclass
    local es : e(scalars)
    foreach s of local es {
        return scalar `s' = e(`s')
    }
    local em : e(macros)
    foreach m of local em {
        return local `m' `"`e(`m')'"'
    }
    local emat : e(matrices)
    foreach M of local emat {
        tempname tmpM
        matrix `tmpM' = e(`M')
        return matrix `M' = `tmpM'
    }
end

* ===========================================================================
* Helper: Binary Resolution (explicit -> AMLGRAPH_BIN -> CARGO_TARGET_DIR ->
*         workspace target/{release,debug} -> PATH)
* ===========================================================================
program define _amlgraph_find_bin, rclass
    args explicit_bin

    local ext = cond(c(os) == "Windows", ".exe", "")

    if `"`explicit_bin'"' != "" {
        capture confirm file `"`explicit_bin'"'
        if _rc == 0 {
            return local binary `"`explicit_bin'"'
            exit
        }
        di as error `"amlgraph: binary() not found: `explicit_bin'"'
        exit 601
    }

    local env_bin : environment AMLGRAPH_BIN
    if `"`env_bin'"' != "" {
        capture confirm file `"`env_bin'"'
        if _rc == 0 {
            return local binary `"`env_bin'"'
            exit
        }
        di as error `"amlgraph: AMLGRAPH_BIN is set but file not found: `env_bin'"'
        exit 601
    }

    local target_dir : environment CARGO_TARGET_DIR
    if `"`target_dir'"' != "" {
        foreach prof in release debug {
            foreach nm in amlgraph amlgraph-cli {
                local cand `"`target_dir'/`prof'/`nm'`ext'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local binary `"`cand'"'
                    exit
                }
            }
        }
    }

    foreach root in "." ".." "../.." "../../.." {
        foreach prof in release debug {
            foreach nm in amlgraph amlgraph-cli {
                local cand `"`root'/target/`prof'/`nm'`ext'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local binary `"`cand'"'
                    exit
                }
            }
        }
    }

    * Fall back to `amlgraph` on system PATH
    return local binary `"amlgraph`ext'"'
end

* ===========================================================================
* Helper: Formatted Stata Summary Table
* ===========================================================================
program define _amlgraph_display
    args subcmd genvar

    di as text "{hline 72}"
    di as result "amlgraph" as text " (Pure Base Rust Engine)  —  subcmd: " as result "`subcmd'"
    di as text "{hline 72}"

    if !missing(e(num_vertices)) {
        if !missing(e(elapsed_ms)) {
            di as text "Graph:         " as text "V = " as result %10.0fc e(num_vertices) ///
               as text "  |  E = " as result %12.0fc e(num_edges) ///
               as text "  |  elapsed = " as result %8.2f e(elapsed_ms) as text " ms"
        }
        else {
            di as text "Graph:         " as text "V = " as result %10.0fc e(num_vertices) ///
               as text "  |  E = " as result %12.0fc e(num_edges)
        }
    }
    if !missing(e(benford_d1_chi2)) {
        di as text "Benford D1:    " as text "chi2 = " as result %9.3f e(benford_d1_chi2) ///
           as text "  (p = " as result %8.2e e(benford_d1_p) as text ")  |  MAD = " ///
           as result %8.6f e(benford_d1_mad) as text "  [" as result `"`e(benford_d1_conformity)'"' as text "]"
    }
    if !missing(e(benford_d12_mad)) {
        di as text "Benford D12:   " as text "chi2 = " as result %9.3f e(benford_d12_chi2) ///
           as text "  (p = " as result %8.2e e(benford_d12_p) as text ")  |  MAD = " ///
           as result %8.6f e(benford_d12_mad) as text "  [" as result `"`e(benford_d12_conformity)'"' as text "]"
    }
    if !missing(e(mantissa_l2)) {
        di as text "Mantissa Arc:  " as text "L2   = " as result %9.6f e(mantissa_l2) ///
           as text "  (p = " as result %8.2e e(mantissa_p) as text ")  |  OOM = " ///
           as result %6.2f e(mantissa_oom)
    }
    if !missing(e(fan_in_count)) {
        di as text "Structuring:   " as text "fan-in = " as result %6.0fc e(fan_in_count) ///
           as text "  |  fan-out = " as result %6.0fc e(fan_out_count) ///
           as text "  |  band edges = " as result %9.0fc e(band_edges_scanned)
    }
    if !missing(e(total_cycles)) {
        di as text "Motifs:        " as text "cycles = " as result %8.0fc e(total_cycles) ///
           as text "  |  layering chains = " as result %8.0fc e(total_layering)
    }
    if !missing(e(pr_iterations)) {
        di as text "PageRank:      " as text "iters  = " as result %6.0f e(pr_iterations) ///
           as text "  |  L1 residual = " as result %9.2e e(pr_residual_l1)
    }
    if !missing(e(ppr_iterations)) {
        di as text "PPR Risk:      " as text "iters  = " as result %6.0f e(ppr_iterations) ///
           as text "  |  L1 residual = " as result %9.2e e(ppr_residual_l1)
    }
    if !missing(e(iforest_mean_score)) {
        di as text "iForest:       " as text "rows   = " as result %8.0fc e(iforest_num_rows) ///
           as text "  |  flagged = " as result %6.0fc e(iforest_flagged) ///
           as text "  |  mean = " as result %6.4f e(iforest_mean_score) ///
           as text "  |  max = " as result %6.4f e(iforest_max_score)
    }
    if "`subcmd'" == "pipeline" & !missing(e(flagged_accounts)) {
        di as text "Pipeline:      " as text "accounts = " as result %8.0fc e(num_accounts) ///
           as text "  |  features = " as result %3.0f e(num_features) ///
           as text "  |  flagged = " as result %6.0fc e(flagged_accounts)
    }
    if "`genvar'" != "" {
        di as text "Generated var: " as result "`genvar'" as text " (row-level Isolation Forest anomaly scores)"
    }
    di as text "{hline 72}"
end

* ===========================================================================
* Pure Built-in Mata RFC-8259 JSON Path Parser & Stata e() Populator
* ===========================================================================
mata:

struct _ag_json_state {
    real rowvector b
    real scalar pos
    real scalar n
    transmorphic nums
    transmorphic strs
}

void _ag_skip_ws(struct _ag_json_state scalar st) {
    real scalar c
    while (st.pos <= st.n) {
        c = st.b[st.pos]
        if (c == 32 | c == 9 | c == 10 | c == 13) {
            st.pos = st.pos + 1
        }
        else {
            return
        }
    }
}

string scalar _ag_parse_string(struct _ag_json_state scalar st) {
    real scalar start, c, esc
    string scalar out
    st.pos = st.pos + 1 // skip opening quote
    out = ""
    start = st.pos
    while (st.pos <= st.n) {
        c = st.b[st.pos]
        if (c == 34) { // '"'
            if (st.pos > start) {
                out = out + char(st.b[|1, start \ 1, (st.pos - 1)|])
            }
            st.pos = st.pos + 1
            return(out)
        }
        if (c == 92) { // '\'
            if (st.pos > start) {
                out = out + char(st.b[|1, start \ 1, (st.pos - 1)|])
            }
            st.pos = st.pos + 1
            esc = st.b[st.pos]
            if      (esc == 34)  out = out + char(34)
            else if (esc == 92)  out = out + "\"
            else if (esc == 47)  out = out + "/"
            else if (esc == 98)  out = out + char(8)
            else if (esc == 102) out = out + char(12)
            else if (esc == 110) out = out + char(10)
            else if (esc == 114) out = out + char(13)
            else if (esc == 116) out = out + char(9)
            else if (esc == 117) { // \uXXXX (ASCII subset fallback)
                st.pos = st.pos + 4
                out = out + "?"
            }
            st.pos = st.pos + 1
            start = st.pos
        }
        else {
            st.pos = st.pos + 1
        }
    }
    _error(3498, "amlgraph: unterminated JSON string")
    return("")
}

void _ag_parse_value(struct _ag_json_state scalar st, string scalar prefix) {
    real scalar c, start, idx, val
    string scalar key, child, raw, s

    _ag_skip_ws(st)
    if (st.pos > st.n) return
    c = st.b[st.pos]

    if (c == 123) { // '{' object
        st.pos = st.pos + 1
        _ag_skip_ws(st)
        if (st.pos <= st.n & st.b[st.pos] == 125) {
            st.pos = st.pos + 1
            return
        }
        while (st.pos <= st.n) {
            _ag_skip_ws(st)
            key = _ag_parse_string(st)
            _ag_skip_ws(st)
            if (st.pos <= st.n & st.b[st.pos] == 58) st.pos = st.pos + 1 // ':'
            child = (prefix == "" ? key : prefix + "." + key)
            _ag_parse_value(st, child)
            _ag_skip_ws(st)
            if (st.pos > st.n) return
            if (st.b[st.pos] == 125) { // '}'
                st.pos = st.pos + 1
                return
            }
            if (st.b[st.pos] == 44) st.pos = st.pos + 1 // ','
        }
        return
    }

    if (c == 91) { // '[' array
        st.pos = st.pos + 1
        _ag_skip_ws(st)
        idx = 0
        if (st.pos <= st.n & st.b[st.pos] == 93) {
            st.pos = st.pos + 1
            asarray(st.nums, prefix + ".__len__", 0)
            return
        }
        while (st.pos <= st.n) {
            child = prefix + "[" + strofreal(idx) + "]"
            _ag_parse_value(st, child)
            idx = idx + 1
            _ag_skip_ws(st)
            if (st.pos > st.n) break
            if (st.b[st.pos] == 93) { // ']'
                st.pos = st.pos + 1
                asarray(st.nums, prefix + ".__len__", idx)
                return
            }
            if (st.b[st.pos] == 44) st.pos = st.pos + 1 // ','
        }
        asarray(st.nums, prefix + ".__len__", idx)
        return
    }

    if (c == 34) { // '"' string
        s = _ag_parse_string(st)
        asarray(st.strs, prefix, s)
        return
    }

    if (c == 116) { // true
        st.pos = st.pos + 4
        asarray(st.nums, prefix, 1)
        return
    }

    if (c == 102) { // false
        st.pos = st.pos + 5
        asarray(st.nums, prefix, 0)
        return
    }

    if (c == 110) { // null
        st.pos = st.pos + 4
        return
    }

    // Number
    start = st.pos
    while (st.pos <= st.n) {
        c = st.b[st.pos]
        if ((c >= 48 & c <= 57) | c == 45 | c == 43 | c == 46 | c == 101 | c == 69) {
            st.pos = st.pos + 1
        }
        else {
            break
        }
    }
    raw = char(st.b[|1, start \ 1, (st.pos - 1)|])
    val = strtoreal(raw)
    asarray(st.nums, prefix, val)
}

void _ag_set_es(struct _ag_json_state scalar st, string scalar jkey, string scalar ename) {
    if (asarray_contains(st.nums, jkey)) {
        st_numscalar("e(" + ename + ")", asarray(st.nums, jkey))
    }
}

void _ag_set_el(struct _ag_json_state scalar st, string scalar jkey, string scalar ename) {
    if (asarray_contains(st.strs, jkey)) {
        st_global("e(" + ename + ")", asarray(st.strs, jkey))
    }
}

void _ag_store_benford_prefix(struct _ag_json_state scalar st, string scalar pfx) {
    string scalar b
    b = (pfx == "" ? "" : pfx + ".")
    _ag_set_es(st, b + "total_input", "benford_total_input")
    _ag_set_es(st, b + "used_count", "benford_used_count")
    _ag_set_es(st, b + "first_digit.chi2_stat", "benford_d1_chi2")
    _ag_set_es(st, b + "first_digit.chi2_pvalue", "benford_d1_p")
    _ag_set_es(st, b + "first_digit.g_stat", "benford_d1_g")
    _ag_set_es(st, b + "first_digit.mad", "benford_d1_mad")
    _ag_set_el(st, b + "first_digit.conformity", "benford_d1_conformity")
    _ag_set_es(st, b + "second_digit.chi2_stat", "benford_d2_chi2")
    _ag_set_es(st, b + "second_digit.chi2_pvalue", "benford_d2_p")
    _ag_set_es(st, b + "second_digit.mad", "benford_d2_mad")
    _ag_set_el(st, b + "second_digit.conformity", "benford_d2_conformity")
    _ag_set_es(st, b + "first_two_digits.chi2_stat", "benford_d12_chi2")
    _ag_set_es(st, b + "first_two_digits.chi2_pvalue", "benford_d12_p")
    _ag_set_es(st, b + "first_two_digits.mad", "benford_d12_mad")
    _ag_set_el(st, b + "first_two_digits.conformity", "benford_d12_conformity")
    _ag_set_es(st, b + "mantissa_arc.l2_stat", "mantissa_l2")
    _ag_set_es(st, b + "mantissa_arc.rayleigh_pvalue", "mantissa_p")
    _ag_set_es(st, b + "mantissa_arc.mean_mantissa", "mantissa_mean")
    _ag_set_es(st, b + "mantissa_arc.variance_mantissa", "mantissa_var")
    _ag_set_es(st, b + "mantissa_arc.order_of_magnitude", "mantissa_oom")
}

void _ag_store_iforest_prefix(struct _ag_json_state scalar st, string scalar pfx) {
    string scalar b
    b = (pfx == "" ? "" : pfx + ".")
    _ag_set_es(st, b + "num_rows", "iforest_num_rows")
    _ag_set_es(st, b + "num_trees", "iforest_num_trees")
    _ag_set_es(st, b + "effective_subsample_size", "iforest_psi")
    _ag_set_es(st, b + "c_psi", "iforest_c_psi")
    _ag_set_es(st, b + "threshold_used", "iforest_threshold")
    _ag_set_es(st, b + "flagged_count", "iforest_flagged")
    _ag_set_es(st, b + "mean_score", "iforest_mean_score")
    _ag_set_es(st, b + "std_score", "iforest_std_score")
    _ag_set_es(st, b + "min_score", "iforest_min_score")
    _ag_set_es(st, b + "max_score", "iforest_max_score")
}

void _ag_load_and_store(
    string scalar json_path,
    string scalar subcmd,
    string scalar genvar,
    string scalar touse_var
) {
    struct _ag_json_state scalar st
    string colvector lines
    string scalar txt, k_row, k_score, k_v, k_s
    real scalar n_top, i, r_idx, sc, n_rows
    real matrix M
    real colvector vec

    lines = cat(json_path)
    if (rows(lines) == 0) {
        _error(3498, "amlgraph: empty JSON output from Rust binary")
    }
    txt = invtokens(lines', char(10))

    st.b = ascii(txt)
    st.pos = 1
    st.n = cols(st.b)
    st.nums = asarray_create("string", 1)
    st.strs = asarray_create("string", 1)
    _ag_parse_value(st, "")

    if (subcmd == "estimate" | subcmd == "parity") {
        _ag_set_el(st, "dataset_mode", "dataset_mode")
        _ag_set_es(st, "threads_effective", "threads")
        _ag_set_es(st, "elapsed_ms", "elapsed_ms")
        _ag_set_es(st, "load_ms", "load_ms")
        _ag_set_es(st, "timings_ms.total_compute_ms", "compute_ms")
        _ag_set_es(st, "graph_summary.num_vertices", "num_vertices")
        _ag_set_es(st, "graph_summary.num_edges", "num_edges")
        _ag_set_es(st, "graph_summary.num_dangling", "num_dangling")
        _ag_set_es(st, "graph_summary.total_volume", "total_volume")
        _ag_store_benford_prefix(st, "benford")
        _ag_set_es(st, "structuring.total_band_edges_scanned", "band_edges_scanned")
        _ag_set_es(st, "structuring.fan_in_count", "fan_in_count")
        _ag_set_es(st, "structuring.fan_out_count", "fan_out_count")
        _ag_set_es(st, "motifs.topological_cycles.total_cycles", "total_cycles")
        _ag_set_es(st, "motifs.topological_cycles.truncated", "cycles_truncated")
        _ag_set_es(st, "motifs.layering_chains.total_chains", "total_layering")
        _ag_set_es(st, "motifs.layering_chains.truncated", "layering_truncated")
        _ag_set_es(st, "pagerank.iterations", "pr_iterations")
        _ag_set_es(st, "pagerank.converged", "pr_converged")
        _ag_set_es(st, "pagerank.residual_l1", "pr_residual_l1")
        _ag_set_es(st, "pagerank.error_bound_l1", "pr_error_bound_l1")
        _ag_set_es(st, "pagerank.dangling_mass", "pr_dangling_mass")
        _ag_set_es(st, "ppr.result.iterations", "ppr_iterations")
        _ag_set_es(st, "ppr.result.converged", "ppr_converged")
        _ag_set_es(st, "ppr.result.residual_l1", "ppr_residual_l1")
        _ag_store_iforest_prefix(st, "iforest")
    }
    else if (subcmd == "benford") {
        _ag_set_el(st, "column", "column")
        _ag_store_benford_prefix(st, "")
    }
    else if (subcmd == "structuring") {
        _ag_set_es(st, "num_vertices", "num_vertices")
        _ag_set_es(st, "num_edges", "num_edges")
        _ag_set_es(st, "total_band_edges_scanned", "band_edges_scanned")
        _ag_set_es(st, "fan_in_count", "fan_in_count")
        _ag_set_es(st, "fan_out_count", "fan_out_count")
    }
    else if (subcmd == "motifs") {
        _ag_set_es(st, "total_cycles", "total_cycles")
        _ag_set_es(st, "cycles_truncated", "cycles_truncated")
        _ag_set_es(st, "total_layering_chains", "total_layering")
        _ag_set_es(st, "layering_truncated", "layering_truncated")
    }
    else if (subcmd == "pagerank" | subcmd == "ppr") {
        _ag_set_es(st, "num_vertices", "num_vertices")
        _ag_set_es(st, "num_edges", "num_edges")
        if (subcmd == "pagerank") {
            _ag_set_es(st, "iterations", "pr_iterations")
            _ag_set_es(st, "converged", "pr_converged")
            _ag_set_es(st, "residual_l1", "pr_residual_l1")
            _ag_set_es(st, "error_bound_l1", "pr_error_bound_l1")
            _ag_set_es(st, "dangling_mass", "pr_dangling_mass")
        }
        else {
            _ag_set_es(st, "iterations", "ppr_iterations")
            _ag_set_es(st, "converged", "ppr_converged")
            _ag_set_es(st, "residual_l1", "ppr_residual_l1")
            _ag_set_es(st, "error_bound_l1", "ppr_error_bound_l1")
            _ag_set_es(st, "dangling_mass", "ppr_dangling_mass")
        }
        if (asarray_contains(st.nums, "top_accounts.__len__")) {
            n_top = asarray(st.nums, "top_accounts.__len__")
            if (n_top > 0) {
                M = J(n_top, 2, .)
                for (i = 0; i < n_top; i++) {
                    k_v = "top_accounts[" + strofreal(i) + "].vertex"
                    k_s = "top_accounts[" + strofreal(i) + "].score"
                    if (asarray_contains(st.nums, k_v)) M[i + 1, 1] = asarray(st.nums, k_v)
                    if (asarray_contains(st.nums, k_s)) M[i + 1, 2] = asarray(st.nums, k_s)
                }
                st_matrix("e(top_scores)", M)
                st_matrixcolstripe("e(top_scores)", (("", "vertex") \ ("", "score")))
            }
        }
    }
    else if (subcmd == "iforest") {
        _ag_store_iforest_prefix(st, "")
        if (genvar != "" & touse_var != "" & asarray_contains(st.nums, "top_anomalies.__len__")) {
            n_rows = asarray(st.nums, "num_rows")
            n_top = asarray(st.nums, "top_anomalies.__len__")
            vec = J(n_rows, 1, .)
            for (i = 0; i < n_top; i++) {
                k_row = "top_anomalies[" + strofreal(i) + "].row"
                k_score = "top_anomalies[" + strofreal(i) + "].score"
                if (asarray_contains(st.nums, k_row) & asarray_contains(st.nums, k_score)) {
                    r_idx = asarray(st.nums, k_row) + 1
                    sc = asarray(st.nums, k_score)
                    if (r_idx >= 1 & r_idx <= n_rows) {
                        vec[r_idx] = sc
                    }
                }
            }
            st_store(., genvar, touse_var, vec)
        }
    }
    else if (subcmd == "pipeline") {
        _ag_set_es(st, "num_accounts", "num_accounts")
        _ag_set_es(st, "num_transactions", "num_transactions")
        _ag_set_es(st, "num_features", "num_features")
        _ag_set_es(st, "flagged_accounts", "flagged_accounts")
    }
}

end
