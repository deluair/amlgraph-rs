* Independent StataNow 19.5 SE + Mata Reference Oracle & Benchmark for amlgraph-rs.
*
* Uses ONLY built-in Stata commands and Mata (zero SSC packages required).
* Implements exact references matching docs/MATH_SPEC.md and benchmarks/bench_python.py:
*   1. Benford's Law suite (D1, D2, D12 chi2/G/MAD/Z/p-values + Mantissa Arc Test)
*   2. Exact O(V+E) fan-in / fan-out structuring (smurfing near $10k CTR threshold)
*   3. Bounded-length elementary topological cycles (L=2..4), temporal flow-preserving
*      cycles (L=2..4, parity), and pass-through layering chains (hops=3..6)
*   4. Sparse power-iteration PageRank & Personalized PageRank (panelsum CSC SpMV)
*   5. 16-feature AML account matrix (Weber et al. 2019) + Liu-Ting-Zhou (2008)
*      Isolation Forest (200 trees, psi=256, max_depth=8)
*
* Writes clean valid JSON to benchmarks/stata_results.json via Stata file open/write.

clear all
set more off
set seed 42
timer clear

mata:
mata clear

// ---------------------------------------------------------------------------
// 0. JSON Buffer & Formatting Helpers
// ---------------------------------------------------------------------------

struct jb_state {
    string colvector lines
    real scalar len
    real scalar cap
}

function jb_init() {
    struct jb_state scalar jb
    jb.cap = 2048
    jb.lines = J(jb.cap, 1, "")
    jb.len = 0
    return(jb)
}

void jb_push(struct jb_state scalar jb, string scalar line) {
    string colvector grown
    if (jb.len >= jb.cap) {
        grown = J(jb.cap * 2, 1, "")
        grown[|1 \ jb.len|] = jb.lines[|1 \ jb.len|]
        jb.lines = grown
        jb.cap = jb.cap * 2
    }
    jb.len = jb.len + 1
    jb.lines[jb.len] = line
}

string scalar json_escape(string scalar s) {
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, `"""', `"\""', .)
    out = subinstr(out, char(8), "\b", .)
    out = subinstr(out, char(12), "\f", .)
    out = subinstr(out, char(10), "\n", .)
    out = subinstr(out, char(13), "\r", .)
    out = subinstr(out, char(9), "\t", .)
    return(out)
}

string scalar json_str(string scalar s) {
    return(`"""' + json_escape(s) + `"""')
}

string scalar json_num(real scalar x) {
    if (missing(x)) return("null")
    if (x == 0) return("0")
    if (x == floor(x) & abs(x) < 1e15) {
        return(strtrim(strofreal(x, "%20.0f")))
    }
    return(strtrim(strofreal(x, "%24.16e")))
}

string scalar json_int(real scalar x) {
    if (missing(x)) return("null")
    return(strtrim(strofreal(round(x), "%20.0f")))
}

string scalar json_bool(real scalar b) {
    return(b ? "true" : "false")
}

// ---------------------------------------------------------------------------
// 1. Numerical Primitives & Metadata Helpers
// ---------------------------------------------------------------------------

real scalar neumaier_sum(real colvector x) {
    real scalar s, c, i, n, v, t
    n = rows(x)
    s = 0
    c = 0
    for (i = 1; i <= n; i++) {
        v = x[i]
        t = s + v
        if (abs(s) >= abs(v)) c = c + ((s - t) + v)
        else c = c + ((v - t) + s)
        s = t
    }
    return(s + c)
}

real scalar median_vec(real colvector x) {
    real colvector xs
    real scalar n, mid
    n = rows(x)
    if (n == 0) return(0)
    xs = sort(x, 1)
    mid = floor(n / 2)
    if (mod(n, 2) == 1) return(xs[mid + 1])
    return(0.5 * (xs[mid] + xs[mid + 1]))
}

real scalar bst_c(real scalar n) {
    real scalar euler_gamma
    euler_gamma = 0.577215664901532860606512090082402431
    if (n <= 1) return(0)
    if (n == 2) return(1)
    return(2 * (ln(n - 1) + euler_gamma) - (2 * (n - 1) / n))
}

string scalar read_metadata_seeds(
    string scalar meta_path,
    string scalar section_name,
    string scalar fallback
) {
    real scalar fh, in_sec, p1, p2
    string matrix line
    string scalar target_sec, target_key, rest
    if (!fileexists(meta_path)) return(fallback)
    fh = _fopen(meta_path, "r")
    if (fh < 0) return(fallback)
    target_sec = `"""' + section_name + `"""'
    target_key = `"""' + "canonical_ppr_seeds" + `"""'
    in_sec = 0
    while ((line = _fget(fh)) != J(0, 0, "")) {
        if (!in_sec) {
            if (strpos(line, target_sec) > 0 & strpos(line, "{") > 0) {
                in_sec = 1
            }
        }
        else {
            if (strpos(line, target_key) > 0) {
                p1 = strpos(line, ":")
                if (p1 > 0) {
                    rest = substr(line, p1 + 1, .)
                    p1 = strpos(rest, `"""')
                    if (p1 > 0) {
                        rest = substr(rest, p1 + 1, .)
                        p2 = strpos(rest, `"""')
                        if (p2 > 0) {
                            fclose(fh)
                            return(substr(rest, 1, p2 - 1))
                        }
                    }
                }
            }
        }
    }
    fclose(fh)
    return(fallback)
}

// ---------------------------------------------------------------------------
// 2. Benford's Law Forensic Suite (Nigrini 2012)
// ---------------------------------------------------------------------------

struct benford_test_res {
    string scalar kind
    real scalar n_valid
    real scalar df
    real scalar chi2_stat
    real scalar chi2_pvalue
    real scalar g_stat
    real scalar g_pvalue
    real scalar mad
    string scalar conformity
    real colvector digits_seq
    real colvector obs_counts
    real colvector exp_counts
    real colvector obs_props
    real colvector exp_props
    real colvector deviations
    real colvector z_stats
    real colvector z_pvals
}

struct benford_suite_res {
    real scalar total_input
    real scalar used_count
    real scalar excluded_non_finite
    real scalar excluded_non_positive
    real scalar excluded_below_min
    struct benford_test_res scalar d1
    struct benford_test_res scalar d2
    struct benford_test_res scalar d12
    real scalar mean_cos
    real scalar mean_sin
    real scalar l2_stat
    real scalar rayleigh_pvalue
    real scalar mean_mantissa
    real scalar variance_mantissa
    real scalar oom
}

string scalar classify_mad(string scalar kind, real scalar mad_val) {
    real scalar c_max, a_max, m_max
    if (kind == "D1") {
        c_max = 0.0060; a_max = 0.0120; m_max = 0.0150
    }
    else if (kind == "D2") {
        c_max = 0.0080; a_max = 0.0100; m_max = 0.0120
    }
    else {
        c_max = 0.0012; a_max = 0.0018; m_max = 0.0022
    }
    if (mad_val <= c_max) return("Close conformity")
    if (mad_val <= a_max) return("Acceptable conformity")
    if (mad_val <= m_max) return("Marginally acceptable conformity")
    return("Nonconformity")
}

struct benford_test_res scalar build_benford_test(
    string scalar kind,
    real colvector digits_seq,
    real colvector counts,
    real colvector exp_probs,
    real scalar n_valid
) {
    struct benford_test_res scalar t
    real scalar k, cont
    real colvector exp_cnt, obs_p, devs, diff, pos_idx, g_terms, abs_dev, se, over
    k = rows(counts)
    exp_cnt = n_valid :* exp_probs
    obs_p = counts :/ n_valid
    devs = obs_p :- exp_probs
    diff = counts :- exp_cnt

    t.kind = kind
    t.n_valid = n_valid
    t.df = k - 1
    t.chi2_stat = max((0, neumaier_sum((diff :* diff) :/ exp_cnt)))
    t.chi2_pvalue = chi2tail(t.df, t.chi2_stat)

    pos_idx = selectindex(counts :> 0)
    if (rows(pos_idx) > 0) {
        g_terms = counts[pos_idx] :* ln(counts[pos_idx] :/ exp_cnt[pos_idx])
        t.g_stat = max((0, 2 * neumaier_sum(g_terms)))
    }
    else {
        t.g_stat = 0
    }
    t.g_pvalue = chi2tail(t.df, t.g_stat)

    t.mad = neumaier_sum(abs(devs)) / k
    t.conformity = classify_mad(kind, t.mad)

    cont = 0.5 / n_valid
    abs_dev = abs(devs)
    se = sqrt(exp_probs :* (1 :- exp_probs) :/ n_valid)
    t.z_stats = J(k, 1, 0)
    over = selectindex(abs_dev :> cont)
    if (rows(over) > 0) {
        t.z_stats[over] = (abs_dev[over] :- cont) :/ se[over]
    }
    t.z_pvals = 2 :* normal(-t.z_stats)

    t.digits_seq = digits_seq
    t.obs_counts = counts
    t.exp_counts = exp_cnt
    t.obs_props = obs_p
    t.exp_props = exp_probs
    t.deviations = devs
    return(t)
}

struct benford_suite_res scalar analyze_benford_suite(real colvector raw) {
    struct benford_suite_res scalar res
    real colvector x_fin, x, l10, expon, abs_exp, pow10, scale, s10, floored, frac
    real colvector in_range, small_p, small_n, big_p, big_n, fast_ok, d12, bad
    real colvector d12_s, counts_d12, counts_d1, counts_d2, probs_d1, probs_d2, probs_d12
    real colvector nearest, mant, zero_m, angles
    real matrix d12_info
    real scalar total_in, n_fin, n_valid, bi, idx, d, k
    string scalar s

    total_in = rows(raw)
    x_fin = select(raw, rowmissing(raw) :== 0)
    n_fin = rows(x_fin)
    x = select(x_fin, x_fin :> 0)
    n_valid = rows(x)
    if (n_valid == 0) _error("No valid positive finite values for Benford analysis")

    res.total_input = total_in
    res.used_count = n_valid
    res.excluded_non_finite = total_in - n_fin
    res.excluded_non_positive = n_fin - n_valid
    res.excluded_below_min = 0

    l10 = log10(x)
    expon = floor(l10)
    abs_exp = abs(expon)
    pow10 = 10 :^ (0::22)
    scale = J(n_valid, 1, 0)
    in_range = (x :>= 1e-290) :& (x :< 1e290)

    small_p = selectindex(in_range :& (abs_exp :< 23) :& (expon :>= 0))
    small_n = selectindex(in_range :& (abs_exp :< 23) :& (expon :< 0))
    big_p   = selectindex(in_range :& (abs_exp :>= 23) :& (expon :>= 0))
    big_n   = selectindex(in_range :& (abs_exp :>= 23) :& (expon :< 0))
    if (rows(small_p) > 0) scale[small_p] = x[small_p] :/ pow10[expon[small_p] :+ 1]
    if (rows(small_n) > 0) scale[small_n] = x[small_n] :* pow10[-expon[small_n] :+ 1]
    if (rows(big_p) > 0)   scale[big_p]   = x[big_p] :/ (10 :^ expon[big_p])
    if (rows(big_n) > 0)   scale[big_n]   = x[big_n] :* (10 :^ (-expon[big_n]))

    s10 = scale :* 10
    floored = floor(s10)
    frac = s10 :- floored
    fast_ok = in_range :& (s10 :>= 10.00000001) :& (s10 :< 99.99999999) :& (frac :> 1e-8) :& (frac :< 1 - 1e-8)
    d12 = floored
    bad = selectindex(!fast_ok)
    for (bi = 1; bi <= rows(bad); bi++) {
        idx = bad[bi]
        s = strtrim(sprintf("%21.11e", x[idx]))
        d12[idx] = strtoreal(substr(s, 1, 1)) * 10 + strtoreal(substr(s, 3, 1))
    }

    d12_s = sort(d12, 1)
    d12_info = panelsetup(d12_s, 1)
    counts_d12 = J(90, 1, 0)
    counts_d12[d12_s[d12_info[,1]] :- 9] = d12_info[,2] :- d12_info[,1] :+ 1

    counts_d1 = J(9, 1, 0)
    for (d = 1; d <= 9; d++) {
        counts_d1[d] = sum(counts_d12[|(d - 1) * 10 + 1 \ d * 10|])
    }
    counts_d2 = J(10, 1, 0)
    for (d = 0; d <= 9; d++) {
        counts_d2[d + 1] = sum(counts_d12[(0::8) :* 10 :+ (d + 1)])
    }

    probs_d1 = log10(1 :+ 1 :/ (1::9))
    probs_d12 = log10(1 :+ 1 :/ (10::99))
    probs_d2 = J(10, 1, 0)
    for (d = 0; d <= 9; d++) {
        probs_d2[d + 1] = neumaier_sum(log10(1 :+ 1 :/ (10 :* (1::9) :+ d)))
    }

    res.d1  = build_benford_test("D1", (1::9), counts_d1, probs_d1, n_valid)
    res.d2  = build_benford_test("D2", (0::9), counts_d2, probs_d2, n_valid)
    res.d12 = build_benford_test("D12", (10::99), counts_d12, probs_d12, n_valid)

    nearest = round(l10)
    mant = l10 :- floor(l10)
    zero_m = selectindex((abs(l10 :- nearest) :< 1e-14) :| (mant :< 0) :| (mant :>= 1))
    if (rows(zero_m) > 0) mant[zero_m] = J(rows(zero_m), 1, 0)

    angles = (2 * pi()) :* mant
    res.mean_cos = quadsum(cos(angles)) / n_valid
    res.mean_sin = quadsum(sin(angles)) / n_valid
    res.l2_stat = res.mean_cos^2 + res.mean_sin^2
    res.rayleigh_pvalue = min((1, max((0, exp(-n_valid * res.l2_stat)))))
    res.mean_mantissa = quadsum(mant) / n_valid
    res.variance_mantissa = (n_valid >= 2 ? variance(mant) : 0)
    res.oom = max((0, log10(max(x)) - log10(min(x))))
    return(res)
}

// ---------------------------------------------------------------------------
// 3. Dual CSR/CSC Graph Structure & Account Interning
// ---------------------------------------------------------------------------

struct aml_graph {
    real scalar num_vertices
    real scalar num_edges
    real scalar num_dangling
    real scalar num_self_loops
    real scalar total_volume
    real scalar min_ts
    real scalar max_ts
    string colvector account_ids
    real colvector src_id
    real colvector dst_id
    real colvector amt
    real colvector ts
    real colvector out_start
    real colvector out_end
    real colvector out_src
    real colvector out_dst
    real colvector out_amt
    real colvector out_ts
    real colvector out_eid
    real colvector in_start
    real colvector in_end
    real colvector in_src
    real colvector in_amt
    real colvector in_ts
    real colvector in_eid
    real colvector out_deg
    real colvector in_deg
    real colvector out_weights
    real colvector in_weights
}

struct aml_graph scalar build_graph_from_stata() {
    struct aml_graph scalar g
    string colvector src_s, dst_s, interleaved, s_sorted
    real colvector ord, is_new, grp_id, first_pos, g_ord, new_vid, inv_vid
    real colvector eid, out_ord, out_src_s, in_ord, in_dst_s, out_u, in_v
    real matrix info, o_info, i_info
    real scalar m, n, k

    src_s = st_sdata(., "src")
    dst_s = st_sdata(., "dst")
    g.amt = st_data(., "amount")
    g.ts = st_data(., "timestamp")
    m = rows(src_s)
    g.num_edges = m

    if (m == 0) _error("Graph CSV has zero rows")

    // Exact first-seen (src, dst) account interning matching Rust & Python
    interleaved = J(2 * m, 1, "")
    interleaved[range(1, 2 * m - 1, 2)] = src_s
    interleaved[range(2, 2 * m, 2)] = dst_s
    ord = order(interleaved, 1)
    s_sorted = interleaved[ord]
    is_new = (1 \ (s_sorted[|2 \ 2 * m|] :!= s_sorted[|1 \ 2 * m - 1|]))
    grp_id = runningsum(is_new)
    info = panelsetup(grp_id, 1)
    n = rows(info)
    first_pos = J(n, 1, 0)
    for (k = 1; k <= n; k++) {
        first_pos[k] = min(ord[|info[k, 1] \ info[k, 2]|])
    }
    g_ord = order(first_pos, 1)
    g.account_ids = s_sorted[info[g_ord, 1]]
    new_vid = J(n, 1, 0)
    new_vid[g_ord] = (1::n)
    inv_vid = J(2 * m, 1, 0)
    inv_vid[ord] = new_vid[grp_id]
    g.src_id = inv_vid[range(1, 2 * m - 1, 2)]
    g.dst_id = inv_vid[range(2, 2 * m, 2)]
    g.num_vertices = n

    g.num_self_loops = sum(g.src_id :== g.dst_id)
    g.total_volume = quadsum(g.amt)
    g.min_ts = min(g.ts)
    g.max_ts = max(g.ts)

    eid = (1::m)
    out_ord = order((g.src_id, g.ts, g.dst_id, eid), (1, 2, 3, 4))
    out_src_s = g.src_id[out_ord]
    g.out_src = out_src_s
    g.out_dst = g.dst_id[out_ord]
    g.out_amt = g.amt[out_ord]
    g.out_ts = g.ts[out_ord]
    g.out_eid = eid[out_ord]

    g.out_start = J(n, 1, 1)
    g.out_end = J(n, 1, 0)
    g.out_deg = J(n, 1, 0)
    g.out_weights = J(n, 1, 0)
    o_info = panelsetup(out_src_s, 1)
    out_u = out_src_s[o_info[, 1]]
    g.out_start[out_u] = o_info[, 1]
    g.out_end[out_u] = o_info[, 2]
    g.out_deg[out_u] = o_info[, 2] :- o_info[, 1] :+ 1
    g.out_weights[out_u] = panelsum(g.out_amt, o_info)
    g.num_dangling = sum(g.out_deg :== 0)

    in_ord = order((g.dst_id, g.ts, g.src_id, eid), (1, 2, 3, 4))
    in_dst_s = g.dst_id[in_ord]
    g.in_src = g.src_id[in_ord]
    g.in_amt = g.amt[in_ord]
    g.in_ts = g.ts[in_ord]
    g.in_eid = eid[in_ord]

    g.in_start = J(n, 1, 1)
    g.in_end = J(n, 1, 0)
    g.in_deg = J(n, 1, 0)
    g.in_weights = J(n, 1, 0)
    i_info = panelsetup(in_dst_s, 1)
    in_v = in_dst_s[i_info[, 1]]
    g.in_start[in_v] = i_info[, 1]
    g.in_end[in_v] = i_info[, 2]
    g.in_deg[in_v] = i_info[, 2] :- i_info[, 1] :+ 1
    g.in_weights[in_v] = panelsum(g.in_amt, i_info)
    return(g)
}

real matrix parse_ppr_seeds(struct aml_graph scalar g, string scalar seed_spec) {
    string rowvector parts, kv
    real scalar np, i, vid, w, cnt
    string scalar item, acct
    real colvector vids, ws
    real matrix out
    transmorphic scalar A

    A = asarray_create("string", 1)
    asarray_notfound(A, 0)
    for (i = 1; i <= g.num_vertices; i++) {
        asarray(A, g.account_ids[i], i)
    }

    parts = tokens(seed_spec, ",")
    np = cols(parts)
    vids = J(np, 1, 0)
    ws = J(np, 1, 0)
    cnt = 0
    for (i = 1; i <= np; i++) {
        item = strtrim(parts[i])
        if (item == "" | item == ",") continue
        if (strpos(item, ":") > 0) {
            kv = tokens(item, ":")
            acct = strtrim(kv[1])
            w = strtoreal(strtrim(kv[cols(kv)]))
        }
        else {
            acct = item
            w = 1
        }
        vid = asarray(A, acct)
        if (vid == 0) _error("Seed account not found: " + acct)
        cnt = cnt + 1
        vids[cnt] = vid
        ws[cnt] = w
    }
    if (cnt == 0) _error("Empty PPR seed specification")
    out = (vids[|1 \ cnt|], ws[|1 \ cnt|])
    return(out)
}

// ---------------------------------------------------------------------------
// 4. Exact O(V+E) Fan-In & Fan-Out Structuring Detector
// ---------------------------------------------------------------------------

struct struct_alert {
    string scalar account
    real scalar vertex_0b
    real scalar tx_count
    real scalar distinct_cp
    real scalar total_amount
    real scalar mean_amount
    real scalar intensity_score
    real scalar total_qualifying_edges
    real scalar window_start
    real scalar window_end
}

struct struct_report {
    real scalar total_band_edges
    real scalar fan_in_count
    real scalar fan_out_count
    struct struct_alert colvector fan_in_alerts
    struct struct_alert colvector fan_out_alerts
    real colvector fan_in_counts
    real colvector fan_out_counts
    real colvector max_intensity
}

real scalar bsearch_idx(real colvector arr, real scalar val) {
    real scalar lo, hi, mid
    lo = 1; hi = rows(arr)
    while (lo <= hi) {
        mid = floor((lo + hi) / 2)
        if (arr[mid] == val) return(mid)
        else if (arr[mid] < val) lo = mid + 1
        else hi = mid - 1
    }
    return(0)
}

struct struct_alert colvector sweep_struct_dir(
    real colvector bv,
    real colvector bcp,
    real colvector bts,
    real colvector bamt,
    real colvector beid,
    string colvector account_ids,
    real scalar ctr_threshold,
    real scalar min_amount,
    real scalar max_amount,
    real scalar window_sec,
    real scalar min_tx,
    real scalar min_cp,
    real scalar min_agg,
    real colvector counts_out,
    real colvector max_int_out
) {
    real colvector b_ord, bv_s, bcp_s, bts_s, bamt_s, cand_rows
    real colvector v_cp, v_ts, v_amt, cp_u, cp_cnt, win_amts, s_ord
    real matrix p_info, sort_key
    real scalar ci, r_p, s_i, e_i, q, ncp, left, right, dist_cp, win_sum
    real scalar cr_idx, cl_idx, ts_r, tx_cnt, ex_s, start_ts, span
    real scalar union_cnt, act_l, act_r, has_act, best_set
    real scalar b_tot, b_tx, b_cp, b_span, b_start, b_l, b_r, better
    real scalar v_id, bw, c_n, k_n, tot_a, mean_a, mean_p, intens, na, i
    struct struct_alert colvector alerts, sorted_alerts

    if (rows(bv) == 0) return(J(0, 1, struct_alert()))
    bw = max_amount - min_amount
    b_ord = order((bv, bts, bcp, beid), (1, 2, 3, 4))
    bv_s = bv[b_ord]
    bcp_s = bcp[b_ord]
    bts_s = bts[b_ord]
    bamt_s = bamt[b_ord]

    p_info = panelsetup(bv_s, 1)
    cand_rows = selectindex((p_info[, 2] :- p_info[, 1] :+ 1) :>= min_tx)
    if (rows(cand_rows) == 0) return(J(0, 1, struct_alert()))

    alerts = J(rows(cand_rows), 1, struct_alert())
    sort_key = J(rows(cand_rows), 2, 0)
    na = 0

    for (ci = 1; ci <= rows(cand_rows); ci++) {
        r_p = cand_rows[ci]
        s_i = p_info[r_p, 1]
        e_i = p_info[r_p, 2]
        v_id = bv_s[s_i]
        q = e_i - s_i + 1
        v_cp = bcp_s[|s_i \ e_i|]
        v_ts = bts_s[|s_i \ e_i|]
        v_amt = bamt_s[|s_i \ e_i|]

        cp_u = uniqrows(v_cp)
        ncp = rows(cp_u)
        cp_cnt = J(ncp, 1, 0)
        left = 1
        dist_cp = 0
        win_sum = 0
        best_set = 0
        b_tot = -1; b_tx = 0; b_cp = 0; b_span = 0; b_start = 0; b_l = 0; b_r = 0
        union_cnt = 0; act_l = 0; act_r = 0; has_act = 0

        for (right = 1; right <= q; right++) {
            cr_idx = bsearch_idx(cp_u, v_cp[right])
            if (cp_cnt[cr_idx] == 0) dist_cp = dist_cp + 1
            cp_cnt[cr_idx] = cp_cnt[cr_idx] + 1
            win_sum = win_sum + v_amt[right]
            ts_r = v_ts[right]

            while (ts_r - v_ts[left] > window_sec) {
                cl_idx = bsearch_idx(cp_u, v_cp[left])
                cp_cnt[cl_idx] = cp_cnt[cl_idx] - 1
                if (cp_cnt[cl_idx] == 0) dist_cp = dist_cp - 1
                win_sum = win_sum - v_amt[left]
                left = left + 1
            }

            tx_cnt = right - left + 1
            if (tx_cnt < min_tx | dist_cp < min_cp) continue
            if (win_sum < min_agg * (1 - 1e-12)) continue
            ex_s = neumaier_sum(v_amt[|left \ right|])
            if (ex_s < min_agg) continue

            if (has_act & left <= act_r + 1) {
                if (right > act_r) act_r = right
            }
            else {
                if (has_act) union_cnt = union_cnt + (act_r - act_l + 1)
                act_l = left
                act_r = right
                has_act = 1
            }

            start_ts = v_ts[left]
            span = ts_r - start_ts
            better = !best_set | (ex_s > b_tot) |
                (ex_s == b_tot & tx_cnt > b_tx) |
                (ex_s == b_tot & tx_cnt == b_tx & dist_cp > b_cp) |
                (ex_s == b_tot & tx_cnt == b_tx & dist_cp == b_cp & span < b_span) |
                (ex_s == b_tot & tx_cnt == b_tx & dist_cp == b_cp & span == b_span & start_ts < b_start)
            if (better) {
                best_set = 1
                b_tot = ex_s; b_tx = tx_cnt; b_cp = dist_cp
                b_span = span; b_start = start_ts; b_l = left; b_r = right
            }
        }

        if (has_act) union_cnt = union_cnt + (act_r - act_l + 1)

        if (best_set) {
            win_amts = v_amt[|b_l \ b_r|]
            tot_a = neumaier_sum(win_amts)
            c_n = b_r - b_l + 1
            k_n = b_cp
            mean_a = tot_a / c_n
            mean_p = neumaier_sum((win_amts :- min_amount) :/ bw) / c_n
            intens = (tot_a / ctr_threshold) * (0.5 + 0.5 * mean_p) * (k_n / c_n)

            counts_out[v_id] = union_cnt
            if (intens > max_int_out[v_id]) max_int_out[v_id] = intens

            na = na + 1
            alerts[na].account = account_ids[v_id]
            alerts[na].vertex_0b = v_id - 1
            alerts[na].tx_count = c_n
            alerts[na].distinct_cp = k_n
            alerts[na].total_amount = tot_a
            alerts[na].mean_amount = mean_a
            alerts[na].intensity_score = intens
            alerts[na].total_qualifying_edges = union_cnt
            alerts[na].window_start = v_ts[b_l]
            alerts[na].window_end = v_ts[b_r]
            sort_key[na, 1] = -intens
            sort_key[na, 2] = v_id - 1
        }
    }

    if (na == 0) return(J(0, 1, struct_alert()))
    s_ord = order(sort_key[|1, 1 \ na, 2|], (1, 2))
    sorted_alerts = J(na, 1, struct_alert())
    for (i = 1; i <= na; i++) {
        sorted_alerts[i] = alerts[s_ord[i]]
    }
    return(sorted_alerts)
}

struct struct_report scalar detect_structuring(struct aml_graph scalar g) {
    struct struct_report scalar rep
    real colvector band_idx, b_src, b_dst, b_ts, b_amt
    real scalar n

    n = g.num_vertices
    rep.fan_in_counts = J(n, 1, 0)
    rep.fan_out_counts = J(n, 1, 0)
    rep.max_intensity = J(n, 1, 0)

    band_idx = selectindex((g.amt :>= 8000) :& (g.amt :< 10000))
    rep.total_band_edges = rows(band_idx)

    if (rep.total_band_edges > 0) {
        b_src = g.src_id[band_idx]
        b_dst = g.dst_id[band_idx]
        b_ts = g.ts[band_idx]
        b_amt = g.amt[band_idx]

        rep.fan_in_alerts = sweep_struct_dir(
            b_dst, b_src, b_ts, b_amt, band_idx, g.account_ids,
            10000, 8000, 10000, 86400, 3, 2, 10000,
            rep.fan_in_counts, rep.max_intensity
        )
        rep.fan_out_alerts = sweep_struct_dir(
            b_src, b_dst, b_ts, b_amt, band_idx, g.account_ids,
            10000, 8000, 10000, 86400, 3, 2, 10000,
            rep.fan_out_counts, rep.max_intensity
        )
    }
    else {
        rep.fan_in_alerts = J(0, 1, struct_alert())
        rep.fan_out_alerts = J(0, 1, struct_alert())
    }
    rep.fan_in_count = rows(rep.fan_in_alerts)
    rep.fan_out_count = rows(rep.fan_out_alerts)
    return(rep)
}

// ---------------------------------------------------------------------------
// 5. Bounded-Length Cycles & Layering Chains
// ---------------------------------------------------------------------------

struct motif_report {
    real colvector topo_counts
    real scalar topo_total
    real scalar topo_truncated
    real colvector cycle_part
    real scalar run_temp
    real colvector temp_counts
    real scalar temp_total
    real scalar temp_truncated
    real colvector lay_counts
    real scalar lay_total
    real scalar lay_truncated
    real colvector lay_part
}

void detect_topo_cycles_alg(
    struct aml_graph scalar g,
    struct motif_report scalar mrep
) {
    real scalar n, u, os, oe, is, ie, nt, i1, v, vos, voe, i2, w, s3, j1, z, zis, zie, j2, s4, k
    real scalar p1, p2, ms, a1, a2
    real matrix pairs, in_pairs, o_info, i_info
    real colvector out_start, out_end, out_nbrs, in_start, in_end, in_nbrs, out_u, in_v, in_ord
    real colvector mark_row, val_row, mark_col, val_col, touched, b, c3_v, tr_a4_v, mut_sum, c4_v

    n = g.num_vertices
    mrep.topo_counts = J(3, 1, 0)
    mrep.topo_truncated = 0
    mrep.cycle_part = J(n, 1, 0)

    pairs = select((g.src_id, g.dst_id), g.src_id :!= g.dst_id)
    if (rows(pairs) == 0) {
        mrep.topo_total = 0
        return
    }
    pairs = uniqrows(pairs)

    out_start = J(n, 1, 1); out_end = J(n, 1, 0)
    o_info = panelsetup(pairs[, 1], 1)
    out_u = pairs[o_info[, 1], 1]
    out_start[out_u] = o_info[, 1]
    out_end[out_u] = o_info[, 2]
    out_nbrs = pairs[, 2]

    in_ord = order(pairs, (2, 1))
    in_pairs = pairs[in_ord, ]
    in_start = J(n, 1, 1); in_end = J(n, 1, 0)
    i_info = panelsetup(in_pairs[, 2], 1)
    in_v = in_pairs[i_info[, 1], 2]
    in_start[in_v] = i_info[, 1]
    in_end[in_v] = i_info[, 2]
    in_nbrs = in_pairs[, 1]

    mark_row = J(n, 1, 0); val_row = J(n, 1, 0)
    mark_col = J(n, 1, 0); val_col = J(n, 1, 0)
    touched = J(n, 1, 0)
    b = J(n, 1, 0); c3_v = J(n, 1, 0); tr_a4_v = J(n, 1, 0)

    for (u = 1; u <= n; u++) {
        os = out_start[u]; oe = out_end[u]
        is = in_start[u]; ie = in_end[u]
        if (os > oe | is > ie) continue
        nt = 0
        for (i1 = os; i1 <= oe; i1++) {
            v = out_nbrs[i1]
            vos = out_start[v]; voe = out_end[v]
            for (i2 = vos; i2 <= voe; i2++) {
                w = out_nbrs[i2]
                if (mark_row[w] != u) {
                    mark_row[w] = u
                    val_row[w] = 1
                    nt = nt + 1
                    touched[nt] = w
                }
                else {
                    val_row[w] = val_row[w] + 1
                }
            }
        }
        if (mark_row[u] == u) b[u] = val_row[u]
        s3 = 0
        for (j1 = is; j1 <= ie; j1++) {
            w = in_nbrs[j1]
            if (mark_row[w] == u) s3 = s3 + val_row[w]
        }
        c3_v[u] = s3

        for (j1 = is; j1 <= ie; j1++) {
            z = in_nbrs[j1]
            zis = in_start[z]; zie = in_end[z]
            for (j2 = zis; j2 <= zie; j2++) {
                w = in_nbrs[j2]
                if (mark_col[w] != u) {
                    mark_col[w] = u
                    val_col[w] = 1
                }
                else {
                    val_col[w] = val_col[w] + 1
                }
            }
        }
        s4 = 0
        for (k = 1; k <= nt; k++) {
            w = touched[k]
            if (mark_col[w] == u) s4 = s4 + val_row[w] * val_col[w]
        }
        tr_a4_v[u] = s4
    }

    mut_sum = J(n, 1, 0)
    for (u = 1; u <= n; u++) {
        os = out_start[u]; oe = out_end[u]
        is = in_start[u]; ie = in_end[u]
        if (os > oe | is > ie) continue
        p1 = os; p2 = is; ms = 0
        while (p1 <= oe & p2 <= ie) {
            a1 = out_nbrs[p1]; a2 = in_nbrs[p2]
            if (a1 == a2) {
                ms = ms + (b[a1] - 1)
                p1 = p1 + 1; p2 = p2 + 1
            }
            else if (a1 < a2) {
                p1 = p1 + 1
            }
            else {
                p2 = p2 + 1
            }
        }
        mut_sum[u] = ms
    }

    c4_v = tr_a4_v :- (b :^ 2) :- mut_sum
    mrep.topo_counts[1] = round(sum(b) / 2)
    mrep.topo_counts[2] = round(sum(c3_v) / 3)
    mrep.topo_counts[3] = round(sum(c4_v) / 4)
    mrep.topo_total = sum(mrep.topo_counts)
    mrep.cycle_part = b :+ c3_v :+ c4_v
}

void detect_temporal_cycles(
    struct aml_graph scalar g,
    struct motif_report scalar mrep
) {
    real scalar m, n, e0, w0, v0, v1, t0, max_ts, d, s_u, e_u, l, r, mid, lo, hi
    real scalar idx, eid, wnode, a_new, ratio, cyc_len, k, has_small, min_w, max_w
    real scalar s_n, e_n, lo_n, hi_n, tp_n, w_prev
    real colvector on_path, path_e, stk_v, stk_wprev, stk_idx, stk_hi

    m = g.num_edges
    n = g.num_vertices
    mrep.temp_counts = J(3, 1, 0)
    mrep.temp_total = 0
    mrep.temp_truncated = 0

    on_path = J(n, 1, 0)
    path_e = J(6, 1, 0)
    stk_v = J(6, 1, 0)
    stk_wprev = J(6, 1, 0)
    stk_idx = J(6, 1, 0)
    stk_hi = J(6, 1, 0)

    for (e0 = 1; e0 <= m; e0++) {
        w0 = g.amt[e0]
        if (w0 < 1000) continue
        v0 = g.src_id[e0]
        v1 = g.dst_id[e0]
        if (v0 == v1) continue
        t0 = g.ts[e0]
        max_ts = t0 + 86400

        s_u = g.out_start[v1]; e_u = g.out_end[v1]
        if (s_u > e_u) continue
        l = s_u; r = e_u + 1
        while (l < r) {
            mid = floor((l + r) / 2)
            if (g.out_ts[mid] < t0) l = mid + 1
            else r = mid
        }
        lo = l
        l = lo; r = e_u + 1
        while (l < r) {
            mid = floor((l + r) / 2)
            if (g.out_ts[mid] <= max_ts) l = mid + 1
            else r = mid
        }
        hi = l - 1
        if (lo > hi) continue

        on_path[v1] = 1
        path_e[1] = e0
        stk_v[1] = v1
        stk_wprev[1] = w0
        stk_idx[1] = lo
        stk_hi[1] = hi
        d = 1
        w_prev = w0
        min_w = w_prev * (0.80 * (1 - 1e-12))
        max_w = w_prev * (1.05 * (1 + 1e-12))

        while (d >= 1) {
            idx = stk_idx[d]
            if (idx > stk_hi[d]) {
                on_path[stk_v[d]] = 0
                d = d - 1
                if (d >= 1) {
                    w_prev = stk_wprev[d]
                    min_w = w_prev * (0.80 * (1 - 1e-12))
                    max_w = w_prev * (1.05 * (1 + 1e-12))
                }
                continue
            }
            stk_idx[d] = idx + 1
            eid = g.out_eid[idx]
            wnode = g.out_dst[idx]
            a_new = g.out_amt[idx]
            if (a_new < 1000 | a_new < min_w | a_new > max_w) continue
            ratio = a_new / w_prev
            if (ratio < 0.80 | ratio > 1.05) continue

            if (wnode == v0) {
                cyc_len = d + 1
                if (cyc_len >= 2 & cyc_len <= 4) {
                    if (g.out_ts[idx] == t0) {
                        ratio = w0 / a_new
                        if (ratio >= 0.80 & ratio <= 1.05) {
                            has_small = (eid < e0)
                            for (k = 2; k <= d; k++) {
                                if (path_e[k] < e0) has_small = 1
                            }
                            if (has_small) continue
                        }
                    }
                    mrep.temp_counts[cyc_len - 1] = mrep.temp_counts[cyc_len - 1] + 1
                    mrep.temp_total = mrep.temp_total + 1
                }
            }
            else if (d + 1 < 4 & !on_path[wnode]) {
                s_n = g.out_start[wnode]; e_n = g.out_end[wnode]
                if (s_n <= e_n) {
                    tp_n = g.out_ts[idx]
                    l = s_n; r = e_n + 1
                    while (l < r) {
                        mid = floor((l + r) / 2)
                        if (g.out_ts[mid] < tp_n) l = mid + 1
                        else r = mid
                    }
                    lo_n = l
                    l = lo_n; r = e_n + 1
                    while (l < r) {
                        mid = floor((l + r) / 2)
                        if (g.out_ts[mid] <= max_ts) l = mid + 1
                        else r = mid
                    }
                    hi_n = l - 1
                    if (lo_n <= hi_n) {
                        d = d + 1
                        on_path[wnode] = 1
                        path_e[d] = eid
                        stk_v[d] = wnode
                        stk_wprev[d] = a_new
                        stk_idx[d] = lo_n
                        stk_hi[d] = hi_n
                        w_prev = a_new
                        min_w = w_prev * (0.80 * (1 - 1e-12))
                        max_w = w_prev * (1.05 * (1 + 1e-12))
                    }
                }
            }
        }
    }
}

void detect_layering_chains(
    struct aml_graph scalar g,
    struct motif_report scalar mrep,
    real scalar max_chains
) {
    real scalar n, ie, n_init, e0, v0, v1, t0, w0, d, s_u, e_u, max_t, l, r, mid, lo, hi
    real scalar idx, wnode, a_new, hret, hops, cret, min_w, max_w, w_prev
    real scalar s_n, e_n, tp_n, max_tn, lo_n, hi_n, k
    real colvector init_e, on_path, stk_v, stk_wprev, stk_idx, stk_hi

    n = g.num_vertices
    mrep.lay_counts = J(4, 1, 0)
    mrep.lay_total = 0
    mrep.lay_truncated = 0
    mrep.lay_part = J(n, 1, 0)

    init_e = selectindex((g.src_id :!= g.dst_id) :& (g.amt :>= 10000))
    n_init = rows(init_e)
    if (n_init == 0) return

    on_path = J(n, 1, 0)
    stk_v = J(8, 1, 0)
    stk_wprev = J(8, 1, 0)
    stk_idx = J(8, 1, 0)
    stk_hi = J(8, 1, 0)

    for (ie = 1; ie <= n_init; ie++) {
        if (mrep.lay_truncated) break
        e0 = init_e[ie]
        v0 = g.src_id[e0]; v1 = g.dst_id[e0]
        t0 = g.ts[e0]; w0 = g.amt[e0]
        s_u = g.out_start[v1]; e_u = g.out_end[v1]
        if (s_u > e_u) continue

        max_t = min((t0 + 86400, t0 + 604800))
        l = s_u; r = e_u + 1
        while (l < r) {
            mid = floor((l + r) / 2)
            if (g.out_ts[mid] < t0) l = mid + 1
            else r = mid
        }
        lo = l
        l = lo; r = e_u + 1
        while (l < r) {
            mid = floor((l + r) / 2)
            if (g.out_ts[mid] <= max_t) l = mid + 1
            else r = mid
        }
        hi = l - 1
        if (lo > hi) continue

        on_path[v0] = 1; on_path[v1] = 1
        stk_v[1] = v0; stk_v[2] = v1
        stk_wprev[1] = w0; stk_idx[1] = lo; stk_hi[1] = hi
        d = 1; w_prev = w0
        min_w = w_prev * (0.85 * (1 - 1e-12))
        max_w = w_prev * (1.02 * (1 + 1e-12))

        while (d >= 1) {
            if (mrep.lay_truncated) {
                on_path[stk_v[d + 1]] = 0
                d = d - 1
                continue
            }
            idx = stk_idx[d]
            if (idx > stk_hi[d]) {
                on_path[stk_v[d + 1]] = 0
                d = d - 1
                if (d >= 1) {
                    w_prev = stk_wprev[d]
                    min_w = w_prev * (0.85 * (1 - 1e-12))
                    max_w = w_prev * (1.02 * (1 + 1e-12))
                }
                continue
            }
            stk_idx[d] = idx + 1
            wnode = g.out_dst[idx]
            if (on_path[wnode]) continue
            a_new = g.out_amt[idx]
            if (a_new < min_w | a_new > max_w) continue
            hret = a_new / w_prev
            if (hret < 0.85 | hret > 1.02) continue

            hops = d + 1
            if (hops >= 3) {
                cret = a_new / w0
                if (cret >= 0.50 & cret <= 1.10) {
                    if (!missing(max_chains) & mrep.lay_total >= max_chains) {
                        mrep.lay_truncated = 1
                        continue
                    }
                    mrep.lay_counts[hops - 2] = mrep.lay_counts[hops - 2] + 1
                    mrep.lay_total = mrep.lay_total + 1
                    for (k = 1; k <= hops; k++) {
                        mrep.lay_part[stk_v[k]] = mrep.lay_part[stk_v[k]] + 1
                    }
                    mrep.lay_part[wnode] = mrep.lay_part[wnode] + 1
                }
            }

            if (hops < 6) {
                s_n = g.out_start[wnode]; e_n = g.out_end[wnode]
                if (s_n <= e_n) {
                    tp_n = g.out_ts[idx]
                    max_tn = min((tp_n + 86400, t0 + 604800))
                    l = s_n; r = e_n + 1
                    while (l < r) {
                        mid = floor((l + r) / 2)
                        if (g.out_ts[mid] < tp_n) l = mid + 1
                        else r = mid
                    }
                    lo_n = l
                    l = lo_n; r = e_n + 1
                    while (l < r) {
                        mid = floor((l + r) / 2)
                        if (g.out_ts[mid] <= max_tn) l = mid + 1
                        else r = mid
                    }
                    hi_n = l - 1
                    if (lo_n <= hi_n) {
                        d = d + 1
                        on_path[wnode] = 1
                        stk_v[d + 1] = wnode
                        stk_wprev[d] = a_new
                        stk_idx[d] = lo_n
                        stk_hi[d] = hi_n
                        w_prev = a_new
                        min_w = w_prev * (0.85 * (1 - 1e-12))
                        max_w = w_prev * (1.02 * (1 + 1e-12))
                    }
                }
            }
        }
        on_path[v0] = 0; on_path[v1] = 0
    }
}

// ---------------------------------------------------------------------------
// 6. Sparse Power-Iteration PageRank & PPR (panelsum CSC SpMV)
// ---------------------------------------------------------------------------

struct pr_csc {
    real scalar n
    real colvector u_col
    real colvector p_col
    real colvector v_uniq
    real matrix v_info
    real colvector dangling
}

struct pr_result {
    real scalar num_vertices
    real scalar num_edges
    real scalar iterations
    real scalar converged
    real scalar residual_l1
    real scalar error_bound_l1
    real scalar dangling_mass
    real scalar sum_scores
    real colvector scores
    real colvector top_idx
}

struct pr_csc scalar build_pr_csc(struct aml_graph scalar g) {
    struct pr_csc scalar csc
    real colvector ord, dst_s, src_s, amt_s, is_new, grp_id, w_col
    real matrix p_info
    real scalar m

    csc.n = g.num_vertices
    csc.dangling = selectindex(g.out_weights :<= 0)
    m = g.num_edges
    if (m == 0) {
        csc.u_col = J(0, 1, 0)
        csc.p_col = J(0, 1, 0)
        csc.v_uniq = J(0, 1, 0)
        csc.v_info = J(0, 2, 0)
        return(csc)
    }

    ord = order((g.dst_id, g.src_id), (1, 2))
    dst_s = g.dst_id[ord]
    src_s = g.src_id[ord]
    amt_s = g.amt[ord]
    if (m == 1) {
        is_new = 1
    }
    else {
        is_new = (1 \ ((dst_s[|2 \ m|] :!= dst_s[|1 \ m - 1|]) :| (src_s[|2 \ m|] :!= src_s[|1 \ m - 1|])))
    }
    grp_id = runningsum(is_new)
    p_info = panelsetup(grp_id, 1)
    w_col = panelsum(amt_s, p_info)
    csc.u_col = src_s[p_info[, 1]]
    csc.p_col = w_col :/ g.out_weights[csc.u_col]

    csc.v_info = panelsetup(dst_s[p_info[, 1]], 1)
    csc.v_uniq = dst_s[p_info[csc.v_info[, 1], 1]]
    return(csc)
}

struct pr_result scalar solve_pagerank(
    struct pr_csc scalar csc,
    real scalar num_edges,
    real colvector personalization,
    real scalar has_pers,
    real scalar damping,
    real scalar tol,
    real scalar max_iter,
    real scalar top_k
) {
    struct pr_result scalar res
    real scalar n, it, oma, d_mass, r_sum, k_top
    real colvector v, d, r_curr, r_next, contrib, sums, t_ord

    n = csc.n
    if (!has_pers) {
        v = J(n, 1, 1 / n)
        d = v
    }
    else {
        v = personalization :/ quadsum(personalization)
        d = v
    }

    r_curr = v
    oma = 1 - damping
    d_mass = (rows(csc.dangling) > 0 ? quadsum(r_curr[csc.dangling]) : 0)
    res.iterations = 0
    res.converged = 0
    res.residual_l1 = .

    for (it = 1; it <= max_iter; it++) {
        res.iterations = it
        r_next = (damping * d_mass) :* d :+ oma :* v
        if (rows(csc.u_col) > 0) {
            contrib = r_curr[csc.u_col] :* csc.p_col
            sums = panelsum(contrib, csc.v_info)
            r_next[csc.v_uniq] = r_next[csc.v_uniq] :+ damping :* sums
        }
        r_sum = quadsum(r_next)
        if (r_sum > 0) r_next = r_next :/ r_sum
        res.residual_l1 = quadsum(abs(r_next :- r_curr))
        d_mass = (rows(csc.dangling) > 0 ? quadsum(r_next[csc.dangling]) : 0)
        r_curr = r_next
        if (res.residual_l1 <= tol) {
            res.converged = 1
            break
        }
    }

    res.num_vertices = n
    res.num_edges = num_edges
    res.error_bound_l1 = (damping / oma) * res.residual_l1
    res.dangling_mass = d_mass
    res.sum_scores = quadsum(r_curr)
    res.scores = r_curr
    k_top = min((top_k, n))
    t_ord = order((-r_curr, (1::n)), (1, 2))
    res.top_idx = t_ord[|1 \ k_top|]
    return(res)
}

// ---------------------------------------------------------------------------
// 7. 16-Feature AML Matrix & Liu-Ting-Zhou (2008) Isolation Forest
// ---------------------------------------------------------------------------

real matrix build_aml_features(
    struct aml_graph scalar g,
    struct struct_report scalar sr,
    struct motif_report scalar mrep,
    real colvector pr_scores,
    real colvector ppr_scores
) {
    real scalar n
    real colvector d_out, d_in, d_tot, s_out, s_in, mean_out, mean_in
    real colvector diff_sq, sum_sq_u, sum_sq, std_out, distinct_cp, cp_u
    real matrix X, u_pairs, cp_info, o_info
    real colvector out_u

    n = g.num_vertices
    d_out = g.out_deg
    d_in = g.in_deg
    d_tot = d_out :+ d_in
    s_out = g.out_weights
    s_in = g.in_weights

    distinct_cp = J(n, 1, 0)
    if (g.num_edges > 0) {
        u_pairs = uniqrows((g.src_id, g.dst_id) \ (g.dst_id, g.src_id))
        cp_info = panelsetup(u_pairs[, 1], 1)
        cp_u = u_pairs[cp_info[, 1], 1]
        distinct_cp[cp_u] = cp_info[, 2] :- cp_info[, 1] :+ 1
    }

    mean_out = (d_out :> 0) :* (s_out :/ rowmax((d_out, J(n, 1, 1))))
    mean_in = (d_in :> 0) :* (s_in :/ rowmax((d_in, J(n, 1, 1))))

    sum_sq = J(n, 1, 0)
    if (g.num_edges > 0) {
        o_info = panelsetup(g.out_src, 1)
        out_u = g.out_src[o_info[, 1]]
        diff_sq = (g.out_amt :- mean_out[g.out_src]) :^ 2
        sum_sq_u = panelsum(diff_sq, o_info)
        sum_sq[out_u] = sum_sq_u
    }
    std_out = (d_out :>= 2) :* sqrt(rowmax((J(n, 1, 0), sum_sq :/ rowmax((d_out :- 1, J(n, 1, 1))))))

    X = J(n, 16, 0)
    X[, 1]  = ln1p(d_out)
    X[, 2]  = ln1p(d_in)
    X[, 3]  = ln1p(s_out)
    X[, 4]  = ln1p(s_in)
    X[, 5]  = (s_out :- s_in) :/ (s_out :+ s_in :+ 1e-12)
    X[, 6]  = distinct_cp :/ rowmax((J(n, 1, 1), d_tot))
    X[, 7]  = ln1p(mean_out)
    X[, 8]  = ln1p(std_out)
    X[, 9]  = ln1p(mean_in)
    X[, 10] = sr.fan_in_counts
    X[, 11] = sr.fan_out_counts
    X[, 12] = sr.max_intensity
    X[, 13] = ln1p(mrep.cycle_part)
    X[, 14] = ln1p(mrep.lay_part)
    X[, 15] = log10(1e-15 :+ pr_scores)
    X[, 16] = log10(1e-15 :+ ppr_scores)
    return(X)
}

struct iforest_res {
    real scalar num_rows
    real scalar num_trees
    real scalar psi
    real scalar seed
    real scalar c_psi
    real scalar threshold_used
    real scalar flagged_count
    real scalar mean_score
    real scalar std_score
    real scalar min_score
    real scalar max_score
    real colvector top_idx
    real colvector scores
    real scalar fit_ms
    real scalar score_ms
}

struct iforest_res scalar run_iforest(
    real matrix X,
    real scalar num_trees,
    real scalar sub_cfg,
    real scalar seed,
    real scalar thresh,
    real scalar top_k
) {
    struct iforest_res scalar res
    real scalar n, psi, p2, hmax, n_nodes, t, j, r_draw, cnt_s
    real scalar n_cnt, stk_top, lo, hi, dep, nid, sz, q, mn, mx, sp
    real scalar nL, lid, rid, d, k_top, t0_fit, t0_score, fit_acc, score_acc
    real colvector X_vec, path_sum, c_arr, sub_idx, perm, sub_p, colv, isL, permL, permR
    real colvector n_feat, n_split, n_left, n_right, n_size
    real colvector stk_lo, stk_hi, stk_dep, stk_id, cur_node, cur_dep, fq, r_int, nd_int, f_int, vals, go_left
    real colvector scores, t_ord
    real rowvector cmin, cmax, active
    real matrix Xs, Xsub
    transmorphic scalar used

    rseed(seed)
    n = rows(X)
    psi = min((sub_cfg, n))
    p2 = 1; hmax = 0
    while (p2 < psi) {
        p2 = p2 * 2
        hmax = hmax + 1
    }
    n_nodes = 2 * psi - 1
    res.num_rows = n
    res.num_trees = num_trees
    res.psi = psi
    res.seed = seed
    res.c_psi = bst_c(psi)
    res.threshold_used = thresh

    c_arr = J(psi, 1, 0)
    for (j = 2; j <= psi; j++) c_arr[j] = bst_c(j)

    X_vec = vec(X)
    path_sum = J(n, 1, 0)
    fit_acc = 0
    score_acc = 0

    for (t = 1; t <= num_trees; t++) {
        t0_fit = timer_value(18)[1]
        timer_on(18)
        if (psi == n) {
            sub_idx = (1::n)
        }
        else {
            sub_idx = J(psi, 1, 0)
            used = asarray_create("real", 1)
            asarray_notfound(used, 0)
            cnt_s = 0
            for (j = n - psi + 1; j <= n; j++) {
                r_draw = min((j, max((1, ceil(runiform(1, 1) * j)))))
                if (asarray(used, r_draw) == 0) {
                    asarray(used, r_draw, 1)
                    cnt_s = cnt_s + 1
                    sub_idx[cnt_s] = r_draw
                }
                else {
                    asarray(used, j, 1)
                    cnt_s = cnt_s + 1
                    sub_idx[cnt_s] = j
                }
            }
        }

        Xs = X[sub_idx, ]
        n_feat = J(n_nodes, 1, 0); n_split = J(n_nodes, 1, 0)
        n_left = J(n_nodes, 1, 0); n_right = J(n_nodes, 1, 0)
        n_size = J(n_nodes, 1, 0)
        stk_lo = J(n_nodes, 1, 0); stk_hi = J(n_nodes, 1, 0)
        stk_dep = J(n_nodes, 1, 0); stk_id = J(n_nodes, 1, 0)
        perm = (1::psi)
        n_cnt = 1; stk_top = 1
        stk_lo[1] = 1; stk_hi[1] = psi; stk_dep[1] = 0; stk_id[1] = 1

        while (stk_top > 0) {
            lo = stk_lo[stk_top]; hi = stk_hi[stk_top]
            dep = stk_dep[stk_top]; nid = stk_id[stk_top]
            stk_top = stk_top - 1
            sz = hi - lo + 1
            if (dep >= hmax | sz <= 1) {
                n_size[nid] = sz
                continue
            }
            sub_p = perm[|lo \ hi|]
            Xsub = Xs[sub_p, ]
            cmin = colmin(Xsub); cmax = colmax(Xsub)
            active = selectindex(cmin :< cmax)
            if (cols(active) == 0) {
                n_size[nid] = sz
                continue
            }
            q = active[min((cols(active), max((1, ceil(runiform(1, 1) * cols(active))))))]
            mn = cmin[q]; mx = cmax[q]
            sp = mn + runiform(1, 1) * (mx - mn)
            if (sp <= mn) sp = mn + (mx - mn) * 0.5
            if (sp <= mn) sp = mx
            if (sp > mx) sp = mx
            colv = Xsub[, q]
            isL = colv :< sp
            permL = select(sub_p, isL)
            permR = select(sub_p, !isL)
            nL = rows(permL)
            if (nL == 0 | nL == sz) {
                n_size[nid] = sz
                continue
            }
            perm[|lo \ lo + nL - 1|] = permL
            perm[|lo + nL \ hi|] = permR
            lid = n_cnt + 1; rid = n_cnt + 2; n_cnt = n_cnt + 2
            n_feat[nid] = q; n_split[nid] = sp; n_left[nid] = lid; n_right[nid] = rid
            stk_top = stk_top + 1
            stk_lo[stk_top] = lo; stk_hi[stk_top] = lo + nL - 1
            stk_dep[stk_top] = dep + 1; stk_id[stk_top] = lid
            stk_top = stk_top + 1
            stk_lo[stk_top] = lo + nL; stk_hi[stk_top] = hi
            stk_dep[stk_top] = dep + 1; stk_id[stk_top] = rid
        }
        timer_off(18)
        fit_acc = fit_acc + (timer_value(18)[1] - t0_fit) * 1000

        t0_score = timer_value(19)[1]
        timer_on(19)
        cur_node = J(n, 1, 1)
        cur_dep = J(n, 1, 0)
        for (d = 0; d < hmax; d++) {
            fq = n_feat[cur_node]
            r_int = selectindex(fq :> 0)
            if (rows(r_int) == 0) break
            nd_int = cur_node[r_int]
            f_int = fq[r_int]
            vals = X_vec[(f_int :- 1) :* n :+ r_int]
            go_left = vals :< n_split[nd_int]
            cur_node[r_int] = go_left :* n_left[nd_int] :+ (!go_left) :* n_right[nd_int]
            cur_dep[r_int] = cur_dep[r_int] :+ 1
        }
        path_sum = path_sum :+ cur_dep :+ c_arr[n_size[cur_node]]
        timer_off(19)
        score_acc = score_acc + (timer_value(19)[1] - t0_score) * 1000
    }

    scores = 2 :^ (-(path_sum :/ num_trees) :/ res.c_psi)
    res.scores = scores
    res.flagged_count = sum(scores :>= thresh)
    res.mean_score = quadsum(scores) / n
    res.std_score = (n >= 2 ? sqrt(variance(scores)) : 0)
    res.min_score = min(scores)
    res.max_score = max(scores)
    k_top = min((top_k, n))
    t_ord = order((-scores, (1::n)), (1, 2))
    res.top_idx = t_ord[|1 \ k_top|]
    res.fit_ms = fit_acc
    res.score_ms = score_acc
    return(res)
}

// ---------------------------------------------------------------------------
// 8. End-to-End Suite Runner & JSON Serialization
// ---------------------------------------------------------------------------

struct suite_result {
    struct aml_graph scalar g
    struct benford_suite_res scalar benford
    struct struct_report scalar structuring
    struct motif_report scalar motifs
    struct pr_result scalar pagerank
    real matrix ppr_seed_pairs
    struct pr_result scalar ppr
    struct iforest_res scalar iforest
    real colvector stage_ms
}

struct suite_result scalar run_aml_suite(
    struct aml_graph scalar g,
    string scalar seed_spec,
    real scalar run_temp,
    real scalar max_chains,
    real scalar num_trees,
    real scalar iforest_seed,
    real scalar top_k
) {
    struct suite_result scalar out
    struct pr_csc scalar csc
    real colvector v_seed
    real matrix X
    real scalar i, t0

    out.g = g
    out.stage_ms = J(9, 1, 0)

    // 1. Benford
    t0 = timer_value(11)[1]
    timer_on(11)
    out.benford = analyze_benford_suite(g.amt)
    timer_off(11)
    out.stage_ms[1] = (timer_value(11)[1] - t0) * 1000

    // 2. Structuring
    t0 = timer_value(12)[1]
    timer_on(12)
    out.structuring = detect_structuring(g)
    timer_off(12)
    out.stage_ms[2] = (timer_value(12)[1] - t0) * 1000

    // 3. Motifs
    t0 = timer_value(13)[1]
    timer_on(13)
    out.motifs.run_temp = run_temp
    detect_topo_cycles_alg(g, out.motifs)
    if (run_temp) detect_temporal_cycles(g, out.motifs)
    detect_layering_chains(g, out.motifs, max_chains)
    timer_off(13)
    out.stage_ms[3] = (timer_value(13)[1] - t0) * 1000

    // 4. PageRank
    t0 = timer_value(14)[1]
    timer_on(14)
    csc = build_pr_csc(g)
    out.pagerank = solve_pagerank(csc, g.num_edges, J(0, 1, 0), 0, 0.85, 1e-12, 500, top_k)
    timer_off(14)
    out.stage_ms[4] = (timer_value(14)[1] - t0) * 1000

    // 5. PPR
    out.ppr_seed_pairs = parse_ppr_seeds(g, seed_spec)
    v_seed = J(g.num_vertices, 1, 0)
    for (i = 1; i <= rows(out.ppr_seed_pairs); i++) {
        v_seed[out.ppr_seed_pairs[i, 1]] = v_seed[out.ppr_seed_pairs[i, 1]] + out.ppr_seed_pairs[i, 2]
    }
    t0 = timer_value(15)[1]
    timer_on(15)
    out.ppr = solve_pagerank(csc, g.num_edges, v_seed, 1, 0.85, 1e-12, 500, top_k)
    timer_off(15)
    out.stage_ms[5] = (timer_value(15)[1] - t0) * 1000

    // 6. 16-Feature Matrix
    t0 = timer_value(16)[1]
    timer_on(16)
    X = build_aml_features(g, out.structuring, out.motifs, out.pagerank.scores, out.ppr.scores)
    timer_off(16)
    out.stage_ms[6] = (timer_value(16)[1] - t0) * 1000

    // 7. Isolation Forest
    out.iforest = run_iforest(X, num_trees, 256, iforest_seed, 0.60, top_k)
    out.stage_ms[7] = out.iforest.fit_ms
    out.stage_ms[8] = out.iforest.score_ms
    out.stage_ms[9] = sum(out.stage_ms[|1 \ 8|])
    return(out)
}

void write_num_array(
    struct jb_state scalar jb,
    string scalar pad,
    real colvector vec,
    real scalar per_line
) {
    real scalar n, i, end_i, j
    string scalar buf
    n = rows(vec)
    for (i = 1; i <= n; i = i + per_line) {
        end_i = min((i + per_line - 1, n))
        buf = pad
        for (j = i; j <= end_i; j++) {
            buf = buf + json_num(vec[j])
            if (j < n) buf = buf + ","
            if (j < end_i) buf = buf + " "
        }
        jb_push(jb, buf)
    }
}

void write_str_array(
    struct jb_state scalar jb,
    string scalar pad,
    string colvector vec,
    real scalar per_line
) {
    real scalar n, i, end_i, j
    string scalar buf
    n = rows(vec)
    for (i = 1; i <= n; i = i + per_line) {
        end_i = min((i + per_line - 1, n))
        buf = pad
        for (j = i; j <= end_i; j++) {
            buf = buf + json_str(vec[j])
            if (j < n) buf = buf + ","
            if (j < end_i) buf = buf + " "
        }
        jb_push(jb, buf)
    }
}

void write_benford_test_json(
    struct jb_state scalar jb,
    string scalar pad,
    string scalar key,
    struct benford_test_res scalar t,
    real scalar include_all_digits,
    real scalar trailing_comma
) {
    real scalar k, i, n_emit, r_i
    real colvector ord, emit_idx
    string scalar p2, p3, row_s, comma

    p2 = pad + "  "
    p3 = pad + "    "
    jb_push(jb, pad + json_str(key) + ": {")
    jb_push(jb, p2 + `""n_valid": "' + json_int(t.n_valid) + ",")
    jb_push(jb, p2 + `""degrees_of_freedom": "' + json_int(t.df) + ",")
    jb_push(jb, p2 + `""chi2_stat": "' + json_num(t.chi2_stat) + ",")
    jb_push(jb, p2 + `""chi2_pvalue": "' + json_num(t.chi2_pvalue) + ",")
    jb_push(jb, p2 + `""g_stat": "' + json_num(t.g_stat) + ",")
    jb_push(jb, p2 + `""g_pvalue": "' + json_num(t.g_pvalue) + ",")
    jb_push(jb, p2 + `""mad": "' + json_num(t.mad) + ",")
    jb_push(jb, p2 + `""conformity": "' + json_str(t.conformity) + ",")

    k = rows(t.digits_seq)
    if (include_all_digits) {
        jb_push(jb, p2 + `""digits": ["')
        emit_idx = (1::k)
    }
    else {
        jb_push(jb, p2 + `""top_z_digits": ["')
        ord = order((-t.z_stats, t.digits_seq), (1, 2))
        n_emit = min((5, k))
        emit_idx = ord[|1 \ n_emit|]
    }
    n_emit = rows(emit_idx)
    for (i = 1; i <= n_emit; i++) {
        r_i = emit_idx[i]
        comma = (i < n_emit ? "," : "")
        row_s = p3 + "{" +
            `""digit": "' + json_int(t.digits_seq[r_i]) + ", " +
            `""observed_count": "' + json_int(t.obs_counts[r_i]) + ", " +
            `""expected_count": "' + json_num(t.exp_counts[r_i]) + ", " +
            `""observed_prop": "' + json_num(t.obs_props[r_i]) + ", " +
            `""expected_prop": "' + json_num(t.exp_props[r_i]) + ", " +
            `""deviation": "' + json_num(t.deviations[r_i]) + ", " +
            `""z_statistic": "' + json_num(t.z_stats[r_i]) + ", " +
            `""z_pvalue": "' + json_num(t.z_pvals[r_i]) + "}" + comma
        jb_push(jb, row_s)
    }
    jb_push(jb, p2 + "]")
    jb_push(jb, pad + "}" + (trailing_comma ? "," : ""))
}

void write_alerts_json(
    struct jb_state scalar jb,
    string scalar pad,
    string scalar key,
    struct struct_alert colvector alerts,
    real scalar limit_n,
    real scalar trailing_comma
) {
    real scalar n, i
    string scalar p2, row_s, comma
    p2 = pad + "  "
    n = min((rows(alerts), limit_n))
    if (n == 0) {
        jb_push(jb, pad + json_str(key) + ": []" + (trailing_comma ? "," : ""))
        return
    }
    jb_push(jb, pad + json_str(key) + ": [")
    for (i = 1; i <= n; i++) {
        comma = (i < n ? "," : "")
        row_s = p2 + "{" +
            `""account": "' + json_str(alerts[i].account) + ", " +
            `""vertex": "' + json_int(alerts[i].vertex_0b) + ", " +
            `""tx_count": "' + json_int(alerts[i].tx_count) + ", " +
            `""distinct_counterparties": "' + json_int(alerts[i].distinct_cp) + ", " +
            `""total_amount": "' + json_num(alerts[i].total_amount) + ", " +
            `""mean_amount": "' + json_num(alerts[i].mean_amount) + ", " +
            `""intensity_score": "' + json_num(alerts[i].intensity_score) + ", " +
            `""total_qualifying_edges": "' + json_int(alerts[i].total_qualifying_edges) + ", " +
            `""window_start": "' + json_int(alerts[i].window_start) + ", " +
            `""window_end": "' + json_int(alerts[i].window_end) + "}" + comma
        jb_push(jb, row_s)
    }
    jb_push(jb, pad + "]" + (trailing_comma ? "," : ""))
}

void write_pr_json(
    struct jb_state scalar jb,
    string scalar pad,
    string scalar key,
    struct pr_result scalar pr,
    string colvector account_ids,
    real scalar include_full,
    real scalar trailing_comma
) {
    string scalar p2, p3, comma
    real scalar k, i, idx

    p2 = pad + "  "
    p3 = pad + "    "
    jb_push(jb, pad + json_str(key) + ": {")
    jb_push(jb, p2 + `""num_vertices": "' + json_int(pr.num_vertices) + ",")
    jb_push(jb, p2 + `""num_edges": "' + json_int(pr.num_edges) + ",")
    jb_push(jb, p2 + `""iterations": "' + json_int(pr.iterations) + ",")
    jb_push(jb, p2 + `""converged": "' + json_bool(pr.converged) + ",")
    jb_push(jb, p2 + `""residual_l1": "' + json_num(pr.residual_l1) + ",")
    jb_push(jb, p2 + `""error_bound_l1": "' + json_num(pr.error_bound_l1) + ",")
    jb_push(jb, p2 + `""dangling_mass": "' + json_num(pr.dangling_mass) + ",")
    jb_push(jb, p2 + `""sum_scores": "' + json_num(pr.sum_scores) + ",")

    k = rows(pr.top_idx)
    jb_push(jb, p2 + `""top_accounts": ["')
    for (i = 1; i <= k; i++) {
        idx = pr.top_idx[i]
        comma = (i < k ? "," : "")
        jb_push(jb, p3 + "{" +
            `""account": "' + json_str(account_ids[idx]) + ", " +
            `""vertex": "' + json_int(idx - 1) + ", " +
            `""score": "' + json_num(pr.scores[idx]) + "}" + comma)
    }
    if (include_full) {
        jb_push(jb, p2 + "],")
        jb_push(jb, p2 + `""scores": ["')
        write_num_array(jb, p3, pr.scores, 10)
        jb_push(jb, p2 + "]")
    }
    else {
        jb_push(jb, p2 + "]")
    }
    jb_push(jb, pad + "}" + (trailing_comma ? "," : ""))
}

void write_suite_json(
    struct jb_state scalar jb,
    string scalar pad,
    string scalar key,
    struct suite_result scalar s,
    real scalar include_full,
    real scalar trailing_comma
) {
    string scalar p2, p3, p4, comma
    real scalar i, k, idx

    p2 = pad + "  "
    p3 = pad + "    "
    p4 = pad + "      "
    jb_push(jb, pad + json_str(key) + ": {")

    // graph_summary
    jb_push(jb, p2 + `""graph_summary": {"')
    jb_push(jb, p3 + `""num_vertices": "' + json_int(s.g.num_vertices) + ",")
    jb_push(jb, p3 + `""num_edges": "' + json_int(s.g.num_edges) + ",")
    jb_push(jb, p3 + `""num_dangling": "' + json_int(s.g.num_dangling) + ",")
    jb_push(jb, p3 + `""num_self_loops": "' + json_int(s.g.num_self_loops) + ",")
    jb_push(jb, p3 + `""total_volume": "' + json_num(s.g.total_volume) + ",")
    jb_push(jb, p3 + `""min_timestamp": "' + json_int(s.g.min_ts) + ",")
    jb_push(jb, p3 + `""max_timestamp": "' + json_int(s.g.max_ts))
    jb_push(jb, p2 + "},")

    // benford
    jb_push(jb, p2 + `""benford": {"')
    jb_push(jb, p3 + `""total_input": "' + json_int(s.benford.total_input) + ",")
    jb_push(jb, p3 + `""used_count": "' + json_int(s.benford.used_count) + ",")
    jb_push(jb, p3 + `""excluded_non_finite": "' + json_int(s.benford.excluded_non_finite) + ",")
    jb_push(jb, p3 + `""excluded_non_positive": "' + json_int(s.benford.excluded_non_positive) + ",")
    jb_push(jb, p3 + `""excluded_below_min": "' + json_int(s.benford.excluded_below_min) + ",")
    write_benford_test_json(jb, p3, "first_digit", s.benford.d1, include_full, 1)
    write_benford_test_json(jb, p3, "second_digit", s.benford.d2, include_full, 1)
    write_benford_test_json(jb, p3, "first_two_digits", s.benford.d12, include_full, 1)
    jb_push(jb, p3 + `""mantissa_arc": {"')
    jb_push(jb, p4 + `""n_valid": "' + json_int(s.benford.used_count) + ",")
    jb_push(jb, p4 + `""mean_cos": "' + json_num(s.benford.mean_cos) + ",")
    jb_push(jb, p4 + `""mean_sin": "' + json_num(s.benford.mean_sin) + ",")
    jb_push(jb, p4 + `""l2_stat": "' + json_num(s.benford.l2_stat) + ",")
    jb_push(jb, p4 + `""rayleigh_pvalue": "' + json_num(s.benford.rayleigh_pvalue) + ",")
    jb_push(jb, p4 + `""mean_mantissa": "' + json_num(s.benford.mean_mantissa) + ",")
    jb_push(jb, p4 + `""variance_mantissa": "' + json_num(s.benford.variance_mantissa) + ",")
    jb_push(jb, p4 + `""order_of_magnitude": "' + json_num(s.benford.oom))
    jb_push(jb, p3 + "}")
    jb_push(jb, p2 + "},")

    // structuring
    jb_push(jb, p2 + `""structuring": {"')
    jb_push(jb, p3 + `""total_band_edges_scanned": "' + json_int(s.structuring.total_band_edges) + ",")
    jb_push(jb, p3 + `""fan_in_count": "' + json_int(s.structuring.fan_in_count) + ",")
    jb_push(jb, p3 + `""fan_out_count": "' + json_int(s.structuring.fan_out_count) + ",")
    if (include_full) {
        write_alerts_json(jb, p3, "fan_in_alerts", s.structuring.fan_in_alerts, s.structuring.fan_in_count, 1)
        write_alerts_json(jb, p3, "fan_out_alerts", s.structuring.fan_out_alerts, s.structuring.fan_out_count, 0)
    }
    else {
        write_alerts_json(jb, p3, "fan_in_alerts", s.structuring.fan_in_alerts, s.structuring.fan_in_count, 1)
        write_alerts_json(jb, p3, "fan_out_alerts", s.structuring.fan_out_alerts, s.structuring.fan_out_count, 1)
        write_alerts_json(jb, p3, "top_fan_in", s.structuring.fan_in_alerts, 20, 1)
        write_alerts_json(jb, p3, "top_fan_out", s.structuring.fan_out_alerts, 20, 0)
    }
    jb_push(jb, p2 + "},")

    // motifs
    jb_push(jb, p2 + `""motifs": {"')
    jb_push(jb, p3 + `""topological_cycles": {"')
    jb_push(jb, p4 + `""total_cycles": "' + json_int(s.motifs.topo_total) + ",")
    jb_push(jb, p4 + `""truncated": "' + json_bool(s.motifs.topo_truncated) + ",")
    jb_push(jb, p4 + `""count_by_length": ["' +
        `"{"length": 2, "count": "' + json_int(s.motifs.topo_counts[1]) + "}, " +
        `"{"length": 3, "count": "' + json_int(s.motifs.topo_counts[2]) + "}, " +
        `"{"length": 4, "count": "' + json_int(s.motifs.topo_counts[3]) + "}]")
    jb_push(jb, p3 + "},")
    if (s.motifs.run_temp) {
        jb_push(jb, p3 + `""temporal_cycles": {"')
        jb_push(jb, p4 + `""total_cycles": "' + json_int(s.motifs.temp_total) + ",")
        jb_push(jb, p4 + `""truncated": "' + json_bool(s.motifs.temp_truncated) + ",")
        jb_push(jb, p4 + `""count_by_length": ["' +
            `"{"length": 2, "count": "' + json_int(s.motifs.temp_counts[1]) + "}, " +
            `"{"length": 3, "count": "' + json_int(s.motifs.temp_counts[2]) + "}, " +
            `"{"length": 4, "count": "' + json_int(s.motifs.temp_counts[3]) + "}]")
        jb_push(jb, p3 + "},")
    }
    else {
        jb_push(jb, p3 + `""temporal_cycles": null,"')
    }
    jb_push(jb, p3 + `""layering_chains": {"')
    jb_push(jb, p4 + `""total_chains": "' + json_int(s.motifs.lay_total) + ",")
    jb_push(jb, p4 + `""truncated": "' + json_bool(s.motifs.lay_truncated) + ",")
    jb_push(jb, p4 + `""count_by_hops": ["' +
        `"{"hops": 3, "count": "' + json_int(s.motifs.lay_counts[1]) + "}, " +
        `"{"hops": 4, "count": "' + json_int(s.motifs.lay_counts[2]) + "}, " +
        `"{"hops": 5, "count": "' + json_int(s.motifs.lay_counts[3]) + "}, " +
        `"{"hops": 6, "count": "' + json_int(s.motifs.lay_counts[4]) + "}]")
    jb_push(jb, p3 + "}")
    jb_push(jb, p2 + "},")

    // pagerank
    write_pr_json(jb, p2, "pagerank", s.pagerank, s.g.account_ids, include_full, 1)

    // ppr
    jb_push(jb, p2 + `""ppr": {"')
    k = rows(s.ppr_seed_pairs)
    jb_push(jb, p3 + `""seed_accounts": ["')
    for (i = 1; i <= k; i++) {
        idx = s.ppr_seed_pairs[i, 1]
        comma = (i < k ? "," : "")
        jb_push(jb, p4 + "{" +
            `""account": "' + json_str(s.g.account_ids[idx]) + ", " +
            `""vertex": "' + json_int(idx - 1) + ", " +
            `""weight": "' + json_num(s.ppr_seed_pairs[i, 2]) + "}" + comma)
    }
    jb_push(jb, p3 + "],")
    write_pr_json(jb, p3, "result", s.ppr, s.g.account_ids, include_full, 0)
    jb_push(jb, p2 + "},")

    // iforest
    jb_push(jb, p2 + `""iforest": {"')
    jb_push(jb, p3 + `""num_rows": "' + json_int(s.iforest.num_rows) + ",")
    jb_push(jb, p3 + `""num_trees": "' + json_int(s.iforest.num_trees) + ",")
    jb_push(jb, p3 + `""effective_subsample_size": "' + json_int(s.iforest.psi) + ",")
    jb_push(jb, p3 + `""seed": "' + json_int(s.iforest.seed) + ",")
    jb_push(jb, p3 + `""c_psi": "' + json_num(s.iforest.c_psi) + ",")
    jb_push(jb, p3 + `""threshold_used": "' + json_num(s.iforest.threshold_used) + ",")
    jb_push(jb, p3 + `""flagged_count": "' + json_int(s.iforest.flagged_count) + ",")
    jb_push(jb, p3 + `""mean_score": "' + json_num(s.iforest.mean_score) + ",")
    jb_push(jb, p3 + `""std_score": "' + json_num(s.iforest.std_score) + ",")
    jb_push(jb, p3 + `""min_score": "' + json_num(s.iforest.min_score) + ",")
    jb_push(jb, p3 + `""max_score": "' + json_num(s.iforest.max_score) + ",")
    k = rows(s.iforest.top_idx)
    jb_push(jb, p3 + `""top_anomalies": ["')
    for (i = 1; i <= k; i++) {
        idx = s.iforest.top_idx[i]
        comma = (i < k ? "," : "")
        jb_push(jb, p4 + "{" +
            `""account": "' + json_str(s.g.account_ids[idx]) + ", " +
            `""row": "' + json_int(idx - 1) + ", " +
            `""score": "' + json_num(s.iforest.scores[idx]) + "}" + comma)
    }
    if (include_full) {
        jb_push(jb, p3 + "],")
        jb_push(jb, p3 + `""scores": ["')
        write_num_array(jb, p4, s.iforest.scores, 10)
        jb_push(jb, p3 + "]")
        jb_push(jb, p2 + "},")
        jb_push(jb, p2 + `""account_ids": ["')
        write_str_array(jb, p3, s.g.account_ids, 10)
        jb_push(jb, p2 + "]")
    }
    else {
        jb_push(jb, p3 + "]")
        jb_push(jb, p2 + "}")
    }
    jb_push(jb, pad + "}" + (trailing_comma ? "," : ""))
}

void write_stage_timings_json(
    struct jb_state scalar jb,
    string scalar pad,
    string scalar key,
    real colvector ms,
    real scalar trailing_comma
) {
    string scalar p2
    p2 = pad + "  "
    jb_push(jb, pad + json_str(key) + ": {")
    jb_push(jb, p2 + `""benford_ms": "' + json_num(ms[1]) + ",")
    jb_push(jb, p2 + `""structuring_ms": "' + json_num(ms[2]) + ",")
    jb_push(jb, p2 + `""motifs_ms": "' + json_num(ms[3]) + ",")
    jb_push(jb, p2 + `""pagerank_ms": "' + json_num(ms[4]) + ",")
    jb_push(jb, p2 + `""ppr_ms": "' + json_num(ms[5]) + ",")
    jb_push(jb, p2 + `""features_ms": "' + json_num(ms[6]) + ",")
    jb_push(jb, p2 + `""iforest_fit_ms": "' + json_num(ms[7]) + ",")
    jb_push(jb, p2 + `""iforest_score_ms": "' + json_num(ms[8]) + ",")
    jb_push(jb, p2 + `""total_compute_ms": "' + json_num(ms[9]))
    jb_push(jb, pad + "}" + (trailing_comma ? "," : ""))
}

struct scale_accum {
    real colvector runs_ms
    real matrix stage_hist
    real scalar wall_ms
    string scalar note
}

struct scale_accum scalar scale_accum_init() {
    struct scale_accum scalar acc
    acc.runs_ms = J(0, 1, 0)
    acc.stage_hist = J(9, 0, 0)
    acc.wall_ms = 0
    acc.note = ""
    return(acc)
}

real scalar record_scale_run(
    struct scale_accum scalar acc,
    real scalar run_idx,
    real scalar cur_run_ms,
    real colvector stage_ms
) {
    acc.runs_ms = acc.runs_ms \ cur_run_ms
    acc.stage_hist = acc.stage_hist , stage_ms
    acc.wall_ms = acc.wall_ms + cur_run_ms
    if (run_idx == 1 & cur_run_ms > 15000) {
        acc.note = "Capped scale iterations to 1 (single iteration >15s to stay within 60s budget); full V=100,000 E=1,000,000 processed."
        return(1)
    }
    if (run_idx < 3 & acc.wall_ms + cur_run_ms > 50000) {
        acc.note = sprintf("Capped scale iterations to %g to stay within 60s budget; full V=100,000 E=1,000,000 processed.", run_idx)
        return(1)
    }
    return(0)
}

end

// ---------------------------------------------------------------------------
// 9. Resolve Benchmark Path & Parity Run (benchmarks/data/parity.csv)
// ---------------------------------------------------------------------------

local bench_prefix "benchmarks"
capture confirm file "`bench_prefix'/data/parity.csv"
if _rc != 0 {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        local bench_prefix "."
    }
    else {
        display as error "Missing parity dataset: benchmarks/data/parity.csv (or data/parity.csv)"
        exit 601
    }
}

timer on 3
import delimited using "`bench_prefix'/data/parity.csv", clear asdouble stringcols(1 2)
mata:
parity_seeds = read_metadata_seeds(st_local("bench_prefix") + "/data/metadata.json", "parity", "acct_0000:1.0,acct_0001:1.0")
parity_g = build_graph_from_stata()
end
timer off 3
qui timer list 3
scalar s_parity_load_ms = r(t3) * 1000

timer on 1
mata:
parity_res = run_aml_suite(parity_g, parity_seeds, 1, ., 200, 42, 20)
end
timer off 1
qui timer list 1
scalar s_parity_ms = r(t1) * 1000

// ---------------------------------------------------------------------------
// 10. Scale Run (benchmarks/data/scale.csv)
// ---------------------------------------------------------------------------

timer on 4
import delimited using "`bench_prefix'/data/scale.csv", clear asdouble stringcols(1 2)
mata:
scale_seeds = read_metadata_seeds(st_local("bench_prefix") + "/data/metadata.json", "scale", "acct_00000:1.0,acct_00001:1.0")
scale_g = build_graph_from_stata()
scale_acc = scale_accum_init()
end
timer off 4
qui timer list 4
scalar s_scale_load_ms = r(t4) * 1000

forvalues r = 1/3 {
    timer clear 2
    timer on 2
    mata: scale_res = run_aml_suite(scale_g, scale_seeds, 0, 50000, 200, 42, 20)
    timer off 2
    qui timer list 2
    scalar s_run_ms = r(t2) * 1000
    mata: st_numscalar("s_stop_early", record_scale_run(scale_acc, `r', st_numscalar("s_run_ms"), scale_res.stage_ms))
    if scalar(s_stop_early) == 1 {
        continue, break
    }
}

// ---------------------------------------------------------------------------
// 11. Build JSON Payload & Write benchmarks/stata_results.json via file write
// ---------------------------------------------------------------------------

local s_stata_ver = c(stata_version)
mata:
parity_ms_val = st_numscalar("s_parity_ms")
parity_load_val = st_numscalar("s_parity_load_ms")
scale_load_val = st_numscalar("s_scale_load_ms")
scale_ms_median = median_vec(scale_acc.runs_ms)
scale_stage_med = J(9, 1, 0)
for (si = 1; si <= 9; si++) {
    scale_stage_med[si] = median_vec(scale_acc.stage_hist[si, ]')
}

jb = jb_init()
jb_push(jb, "{")
jb_push(jb, `"  "engine": "StataNow 19.5 SE","')
jb_push(jb, `"  "stata_version": "' + json_str(st_local("s_stata_ver")) + ",")
jb_push(jb, `"  "stata_edition": "' + json_str("SE") + ",")
write_suite_json(jb, "  ", "parity_metrics", parity_res, 1, 1)
jb_push(jb, `"  "parity_ms": "' + json_num(parity_ms_val) + ",")
jb_push(jb, `"  "parity_load_ms": "' + json_num(parity_load_val) + ",")
write_stage_timings_json(jb, "  ", "parity_stage_timings", parity_res.stage_ms, 1)
jb_push(jb, `"  "scale_ms_median": "' + json_num(scale_ms_median) + ",")
jb_push(jb, `"  "scale_runs_ms": ["')
write_num_array(jb, "    ", scale_acc.runs_ms, 10)
jb_push(jb, "  ],")
jb_push(jb, `"  "scale_n": "' + json_int(scale_g.num_edges) + ",")
jb_push(jb, `"  "scale_num_vertices": "' + json_int(scale_g.num_vertices) + ",")
jb_push(jb, `"  "scale_load_ms": "' + json_num(scale_load_val) + ",")
if (scale_acc.note != "") {
    jb_push(jb, `"  "scale_note": "' + json_str(scale_acc.note) + ",")
}
write_stage_timings_json(jb, "  ", "scale_stage_timings", scale_stage_med, 1)
write_suite_json(jb, "  ", "scale_metrics", scale_res, 0, 0)
jb_push(jb, "}")

json_lines = jb.lines[|1 \ jb.len|]
st_numscalar("s_json_nlines", rows(json_lines))
st_numscalar("s_scale_ms_median", scale_ms_median)
st_numscalar("s_scale_runs_n", rows(scale_acc.runs_ms))
st_numscalar("s_scale_edges", scale_g.num_edges)
end

capture file close fh
file open fh using "`bench_prefix'/stata_results.json", write replace
local n_l = scalar(s_json_nlines)
forvalues i = 1/`n_l' {
    mata: st_local("ln", json_lines[`i'])
    file write fh `"`macval(ln)'"' _n
}
file close fh

display as text "StataNow 19.5 SE benchmark complete: parity_ms=" %10.2f scalar(s_parity_ms) ///
    " scale_ms_median=" %10.2f scalar(s_scale_ms_median) ///
    " runs=" scalar(s_scale_runs_n) " n=" scalar(s_scale_edges)

exit, clear
