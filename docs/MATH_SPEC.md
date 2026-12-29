# Mathematical Specification — `amlgraph-rs`

**Title:** Bank Payment Graph Analytics: Structuring Motifs, Personalized PageRank, Benford Forensics & Isolation Forest in Pure Base Rust  
**Precision Standard:** IEEE-754 binary64 (`f64`), zero external crates (`std` only), deterministic multi-core execution via `std::thread::scope`.  
**Parity Targets:** $\le 10^{-10}$ $L_1$/$L_\infty$ error on PageRank and Personalized PageRank; exact integer parity on structuring and bounded-length motif counts; exact floating-point parity ($\le 10^{-12}$) on Benford $\chi^2$, Nigrini MAD, $Z$-statistics, and p-values.

---

## 1. Directed Weighted Transaction Multigraph & Dual CSR/CSC Engine

### 1.1 Graph Formalism

A bank payment ledger is represented as a directed, edge-weighted, timestamped multigraph:
$$G = (V, E, \mathrm{src}, \mathrm{dst}, w, t)$$
where:
- $V = \{0, 1, \dots, n - 1\}$ is the indexed set of bank accounts ($n = |V|$), bijectively mapped to external account identifiers via an internal dictionary $\phi: \Sigma^* \leftrightarrow V$.
- $E = \{0, 1, \dots, m - 1\}$ is the multiset of directed payment transactions ($m = |E|$).
- $\mathrm{src}: E \to V$ and $\mathrm{dst}: E \to V$ assign originator and beneficiary accounts to each transaction $e \in E$.
- $w: E \to \mathbb{R}_{>0}$ assigns strictly positive finite transaction amounts ($0 < w_e < \infty$, validated on ingest).
- $t: E \to \mathbb{Z}$ assigns integer settlement timestamps (e.g., Unix epoch seconds or monotonic ledger ticks).

For each vertex $u \in V$, define outgoing and incoming edge incidence sets:
$$\delta^+(u) = \{e \in E : \mathrm{src}(e) = u\}, \qquad \delta^-(u) = \{e \in E : \mathrm{dst}(e) = u\}$$
with multigraph degrees $d^+(u) = |\delta^+(u)|$, $d^-(u) = |\delta^-(u)|$, and compensated out/in strengths (total payment volumes):
$$s^+(u) = \sum_{e \in \delta^+(u)} w_e, \qquad s^-(u) = \sum_{e \in \delta^-(u)} w_e$$
computed via Neumaier (1974) compensated summation (Section 8.1). The set of **dangling vertices** (sinks with no outgoing transitions) is:
$$\mathcal{D} = \{u \in V : d^+(u) = 0\}$$
Because all ingested edge weights satisfy $w_e > 0$, $d^+(u) = 0 \iff s^+(u) = 0$. Self-loops ($\mathrm{src}(e) = \mathrm{dst}(e)$) are supported by default and can be filtered at build time via `allow_self_loops: bool`.

### 1.2 Dual CSR + CSC Storage Layout

To support both forward traversal (fan-out structuring, cycle/layering DFS) and race-free pull-based reverse traversal (fan-in structuring, parallel PageRank SpMV) in contiguous cache-friendly memory, `TransactionGraph` stores both Compressed Sparse Row (CSR) and Compressed Sparse Column (CSC) index structures:

- **Edge SoA (Structure of Arrays):**
  - `edge_src: Vec<usize>` ($\in V^m$), `edge_dst: Vec<usize>` ($\in V^m$)
  - `edge_amount: Vec<f64>` ($\in \mathbb{R}_{>0}^m$), `edge_timestamp: Vec<i64>` ($\in \mathbb{Z}^m$)
- **CSR (Outgoing Adjacency):**
  - `out_offsets: Vec<usize>` of length $n + 1$, with $\text{out\_offsets}[0] = 0$, $\text{out\_offsets}[n] = m$, and $\text{out\_offsets}[u+1] - \text{out\_offsets}[u] = d^+(u)$.
  - `out_targets: Vec<usize>` of length $m$: target vertex for each outgoing incidence slot.
  - `out_edge_ids: Vec<usize>` of length $m$: index into the edge SoA.
- **CSC (Incoming Adjacency):**
  - `in_offsets: Vec<usize>` of length $n + 1$, with $\text{in\_offsets}[0] = 0$, $\text{in\_offsets}[n] = m$, and $\text{in\_offsets}[v+1] - \text{in\_offsets}[v] = d^-(v)$.
  - `in_sources: Vec<usize>` of length $m$: source vertex for each incoming incidence slot.
  - `in_edge_ids: Vec<usize>` of length $m$: index into the edge SoA.

### 1.3 Canonical Slice Ordering & Complexity

Within every vertex's outgoing slice $\text{out\_offsets}[u] \dots \text{out\_offsets}[u+1]$ and incoming slice $\text{in\_offsets}[v] \dots \text{in\_offsets}[v+1]$, entries are canonically sorted by the lexicographic key:
$$\kappa(e) = (t_e,\; \text{neighbor}(e),\; e)$$
This ordering provides two critical guarantees:
1. **Bit-identical determinism:** Slice traversals do not depend on hash map iteration order.
2. **Exact $O(V + E)$ temporal queries:** Sliding time-window sweeps run in linear time without re-sorting, and temporal DFS finds the earliest successor edge with $t_{e'} \ge t_e$ via binary search in $O(\log d^+(v))$.

**Construction Complexity:** Prefix-sum scatter builds CSR and CSC in $O(V + E)$ time and $O(V + E)$ memory. When input transactions arrive in non-decreasing timestamp order (standard bank ledger order), per-vertex timestamp order is already preserved and sorting is $O(V + E)$ (ties broken deterministically by neighbor and edge ID); for arbitrary unsorted input, per-vertex sorting costs $O\!\left(V + E + \sum_{u \in V} \big(d^+(u)\log d^+(u) + d^-(u)\log d^-(u)\big)\right)$.

---

## 2. Exact $O(V + E)$ Fan-In & Fan-Out Structuring (Smurfing) Detection

### 2.1 Regulatory & Mathematical Definition

Under the U.S. Bank Secrecy Act (31 U.S.C. § 5313; 31 C.F.R. § 1010.311), financial institutions must file a Currency Transaction Report (CTR) for cash transactions exceeding $\tau_{\mathrm{CTR}} = \$10{,}000$. **Structuring** (or **smurfing**, 31 U.S.C. § 5324) splits a larger transfer into multiple sub-threshold transfers just below $\tau_{\mathrm{CTR}}$ within a short temporal window $\Delta t > 0$.

Fix detection parameters:
- Near-threshold band $[\tau_{\min}, \tau_{\max})$ with $0 < \tau_{\min} < \tau_{\max} \le \tau_{\mathrm{CTR}}$ (default $[\$8{,}000, \$10{,}000)$, $\tau_{\mathrm{CTR}} = \$10{,}000$).
- Maximum rolling window duration $\Delta t \ge 0$ (e.g., $86{,}400\text{ s}$ for 24 hours or $259{,}200\text{ s}$ for 72 hours).
- Minimum transaction count $m_{\min} \ge 2$ (default $3$).
- Minimum distinct counterparties $k_{\min} \ge 1$ (default $2$ for multi-mule fan-in/fan-out smurfing).
- Minimum aggregate volume $\tau_{\mathrm{agg}} > 0$ (default $\tau_{\mathrm{agg}} = \tau_{\mathrm{CTR}} = \$10{,}000$).

An edge $e \in E$ is **band-qualifying** iff $w_e \in [\tau_{\min}, \tau_{\max})$.

- **Fan-In Structuring (Gather Smurfing) at beneficiary $v \in V$:**  
  For a timestamp window $[t_a, t_b]$ with $0 \le t_b - t_a \le \Delta t$, let
  $$S^-(v; t_a, t_b) = \left\{e \in \delta^-(v) : t_e \in [t_a, t_b],\; \tau_{\min} \le w_e < \tau_{\max}\right\}.$$
  Window $[t_a, t_b]$ triggers a fan-in structuring event at $v$ iff:
  $$|S^-(v; t_a, t_b)| \ge m_{\min}, \qquad \left|\{\mathrm{src}(e) : e \in S^-(v; t_a, t_b)\}\right| \ge k_{\min}, \qquad \sum_{e \in S^-(v; t_a, t_b)} w_e \ge \tau_{\mathrm{agg}}.$$

- **Fan-Out Structuring (Scatter Smurfing) at originator $u \in V$:**  
  Symmetrically, let
  $$S^+(u; t_a, t_b) = \left\{e \in \delta^+(u) : t_e \in [t_a, t_b],\; \tau_{\min} \le w_e < \tau_{\max}\right\}.$$
  Window $[t_a, t_b]$ triggers a fan-out structuring event at $u$ iff:
  $$|S^+(u; t_a, t_b)| \ge m_{\min}, \qquad \left|\{\mathrm{dst}(e) : e \in S^+(u; t_a, t_b)\}\right| \ge k_{\min}, \qquad \sum_{e \in S^+(u; t_a, t_b)} w_e \ge \tau_{\mathrm{agg}}.$$

### 2.2 Structuring Intensity Score

For any qualifying window $S$ with total volume $W(S) = \sum_{e \in S} w_e$, transaction count $c = |S|$, and distinct counterparty count $k$, define the **threshold-proximity weight** of edge $e \in S$:
$$\pi(e) = \frac{w_e - \tau_{\min}}{\tau_{\max} - \tau_{\min}} \in [0, 1)$$
so amounts immediately below $\tau_{\max}$ (e.g., $\$9{,}950$) yield $\pi(e) \to 1$. The composite structuring intensity score is:
$$\sigma(S) = \left(\frac{W(S)}{\tau_{\mathrm{CTR}}}\right) \cdot \left(\frac{1}{2} + \frac{1}{2c}\sum_{e \in S} \pi(e)\right) \cdot \left(\frac{k}{c}\right)$$
where the first factor measures CTR-multiple severity ($\ge 1$ when $\tau_{\mathrm{agg}} \ge \tau_{\mathrm{CTR}}$), the second factor rewards tight clustering beneath $\tau_{\max}$ in $[0.5, 1)$, and the third factor rewards counterparty dispersion ($k/c \in (0, 1]$).

### 2.3 Exact $O(V + E)$ Two-Pointer Algorithm with Epoch-Stamped Counterparty Table

To guarantee strict $O(V + E)$ worst-case time complexity without hash-table overhead or $O(V)$ per-vertex buffer zeroing:
1. Allocate two reusable arrays of length $n$: `cp_epoch: Vec<u64>` (initialized to 0) and `cp_count: Vec<u32>` (initialized to 0), plus a scalar `epoch: u64 = 0`.
2. For each vertex $v \in \{0, \dots, n - 1\}$:
   - Increment `epoch += 1` (if `epoch == u64::MAX`, reset `cp_epoch` once).
   - Extract or stream band-qualifying edges $e_0, e_1, \dots, e_{q-1}$ from `in_slice(v)` (for fan-in) or `out_slice(u)` (for fan-out), which are already sorted by $t_e$.
   - Maintain sliding window $[l, r]$ ($0 \le l \le r < q$), Neumaier running sum `win_sum` (exact subtraction or periodic exact recomputation on window shrink; note: to prevent catastrophic cancellation when adding and subtracting floats in long sliding windows, maintain exact `f64` sum via an integer micro-unit shadow or recompute the active window sum only at candidate peaks while updating incrementally with Neumaier summation — specifically, verifying candidate peaks with a direct Neumaier sweep when `win_sum >= tau_agg * (1.0 - 1e-12)` guarantees zero floating-point drift!), and `distinct_cp: usize`.
   - When adding counterparty $c$: if `cp_epoch[c] != epoch`, set `cp_epoch[c] = epoch`, `cp_count[c] = 1`, `distinct_cp += 1`; else if `cp_count[c] == 0`, set `cp_count[c] = 1`, `distinct_cp += 1`; else `cp_count[c] += 1`.
   - While $t_{e_r} - t_{e_l} > \Delta t$: remove counterparty of $e_l$ (`cp_count[c] -= 1`; if `0`, `distinct_cp -= 1`), shrink window, increment $l$.
   - Whenever $(r - l + 1) \ge m_{\min}$, `distinct_cp >= k_min`, and `win_sum >= tau_agg`: record candidate window $[l, r]$.

**Canonical Peak-Window Reporting (Exact Parity Semantics):**
For each vertex $v$ with at least one qualifying window, `StructuringDetector` reports one canonical `StructuringAlert` per direction (`FanIn`, `FanOut`) corresponding to the **maximum-volume qualifying window** (ties broken deterministically by: larger transaction count $|S|$, larger distinct counterparty count $k$, smaller window span $t_r - t_l$, earliest start timestamp $t_l$). Additionally, `total_qualifying_edges` records the exact count of band-qualifying edges belonging to the union of all qualifying windows at $v$ (computed in a single linear interval-union pass over qualifying $[l, r]$ intervals).

**Complexity:** Each edge enters and exits the two-pointer window at most once. Counterparty tracking is $O(1)$ worst-case per edge. Total time across all $V$ vertices is strictly $\Theta(V + E)$; auxiliary space is $\Theta(V)$.

---

## 3. Bounded-Length Cycle & Layering Motif Detection

### 3.1 Elementary Directed Cycles

An **elementary directed cycle** of length $L \ge 2$ is a closed walk $(v_0, v_1, \dots, v_{L-1}, v_0)$ with pairwise distinct vertices $v_0, \dots, v_{L-1} \in V$ and directed edges $e_j = (v_j \to v_{(j+1)\bmod L})$ for $j = 0, \dots, L-1$. In AML forensics, short cycles ($L \in \{2, 3, 4, 5\}$) correspond to **round-tripping** and **wash-trading** loops where funds return to the originator through shell intermediaries.

We specify two exact counting modes, both with strict canonical deduplication:

#### Mode A: Static Topological Simple Cycles (`CycleMode::TopologicalSimple`)
1. Collapse parallel edges into unique directed arcs $A = \{(u, v) \in V \times V : u \ne v,\; \exists e \in E \text{ with } \mathrm{src}(e) = u, \mathrm{dst}(e) = v\}$, sorted by target $v$ per vertex $u$.
2. **Canonical Root Constraint (Tiernan 1970; Johnson 1975):** Every elementary cycle has a unique minimum vertex $v_0 = \min_{0 \le j < L} v_j$. Restrict search rooted at $v_0$ to the induced subgraph on $V_{\ge v_0} = \{u \in V : u \ge v_0\}$.
3. **Bidirectional Distance Pruning:** Before exploring from root $v_0$ for length bound $L_{\max}$, compute backward shortest-path hop distances $b_{v_0}(u) = \mathrm{dist}_{G[V_{\ge v_0}]}(u \to v_0)$ up to depth $L_{\max} - 1$ using a bounded reverse BFS on the CSC adjacency restricted to $V_{\ge v_0}$ (using an epoch-stamped distance array so memory is $O(V)$ with zero full-array resets). During forward DFS at depth $d$ (having visited $v_0, \dots, v_d$), a neighbor $w > v_0$ is pruned immediately unless $d + 1 + b_{v_0}(w) \le L_{\max}$.
4. Every cycle of length $L \in [L_{\min}, L_{\max}]$ is enumerated **exactly once**, matching `networkx.simple_cycles(G, length_bound=L_max)` with zero count discrepancy.

#### Mode B: Temporal Flow-Preserving Multigraph Cycles (`CycleMode::TemporalFlow`)
For each starting transaction $e_0 = (v_0 \to v_1)$ with $v_0 \ne v_1$ and $w_{e_0} \ge w_{\min}$:
- Extend along edges $e_j = (v_j \to v_{j+1})$ with $v_{j+1} \notin \{v_1, \dots, v_j\}$ (allowing $v_{j+1} = v_0$ to close the cycle when $j + 1 \ge L_{\min}$) satisfying:
  1. **Temporal monotonicity & horizon:**
     $$t_{e_{j-1}} \le t_{e_j} \quad \text{and} \quad t_{e_j} - t_{e_0} \le \Delta t_{\mathrm{cycle}}$$
  2. **Hop-to-hop flow retention:**
     $$\alpha_{\min} \le \frac{w_{e_j}}{w_{e_{j-1}}} \le \alpha_{\max}$$
     (e.g., $\alpha_{\min} = 0.80, \alpha_{\max} = 1.05$, capturing $0\text{–}20\%$ intermediary fees/commissions).
- **Canonicalization under Timestamp Ties:** If $t_{e_0} < t_{e_{L-1}}$, the chronological origin $e_0$ is strictly unique. If all edges in the cycle share the exact same timestamp ($t_{e_0} = t_{e_1} = \dots = t_{e_{L-1}}$) **and** the wrap-around transition satisfies $\alpha_{\min} \le w_{e_0} / w_{e_{L-1}} \le \alpha_{\max}$ (so all $L$ cyclic rotations are valid flow-preserving cycles), enforce $e_0 = \min_j e_j$ (minimum edge ID) so equal-timestamp cycles are never counted $L$ times; otherwise $e_0$ is already the unique valid starting edge and is emitted without edge-ID filtering (preserving strict row-permutation invariance).

### 3.2 Bounded-Length Layering Chains

A **layering chain** (peel / pass-through chain) of hop length $k \in [k_{\min}, k_{\max}]$ (default $k_{\min} = 3, k_{\max} = 6$) is an elementary directed path of $k$ edges $(e_0, e_1, \dots, e_{k-1})$ visiting $k + 1$ pairwise distinct vertices $(v_0, v_1, \dots, v_k)$ such that:
1. Initial principal meets threshold: $w_{e_0} \ge w_{\min}$.
2. **Per-hop dwell time and total transit time:**
   $$0 \le t_{e_j} - t_{e_{j-1}} \le \Delta t_{\mathrm{hop}} \quad (\forall j = 1,\dots,k-1), \qquad t_{e_{k-1}} - t_{e_0} \le \Delta t_{\mathrm{total}}$$
3. **Hop-by-hop amount preservation:**
   $$\rho_{\min} \le \frac{w_{e_j}}{w_{e_{j-1}}} \le \rho_{\max} \quad (\forall j = 1,\dots,k-1)$$
   with cumulative retention ratio $R = w_{e_{k-1}} / w_{e_0} \in [\rho_{\mathrm{cum,min}}, \rho_{\mathrm{cum,max}}]$.
4. **Canonical edge-ID strictness for zero-lag ties:** when $t_{e_j} = t_{e_{j-1}}$, edges remain strictly distinct because $v_0, \dots, v_k$ are pairwise distinct.

**Search Optimization:** Because each vertex's CSR outgoing slice is sorted by `t_e`, at vertex $v_j$ after arriving via edge $e_{j-1}$ at time $t_{e_{j-1}}$, binary search (`partition_point`) locates the exact contiguous slice of outgoing edges with $t_e \in [t_{e_{j-1}}, \min(t_{e_{j-1}} + \Delta t_{\mathrm{hop}}, t_{e_0} + \Delta t_{\mathrm{total}})]$, skipping all non-causal edges in $O(\log d^+(v_j))$.

### 3.3 Complexity & Truncation Safety

For bounded length $L_{\max}$, worst-case topological cycle enumeration is $O\!\left(\sum_{v \in V} (|V_{\ge v}| + |E_{\ge v}| + c_v L_{\max})\right)$ in Johnson-style pruned traversal and $O\!\left(m \cdot \bar{d}_{\mathrm{eff}}^{L_{\max}-1}\right)$ for unconstrained dense hubs, where $\bar{d}_{\mathrm{eff}}$ is the effective pruned out-degree. Both `CycleConfig` and `LayeringConfig` expose an explicit `max_results: Option<usize>` budget; whenever a cap is hit, the result sets `truncated = true` so callers never confuse a capped sample with an exact global count.

---

## 4. Sparse Power-Iteration PageRank & Personalized PageRank (PPR)

### 4.1 Stochastic Transition Operator

Given a directed weighted multigraph $G = (V, E, w)$, construct the collapsed sparse transition weights $M_{uv} \ge 0$ for each ordered pair $(u, v) \in V \times V$ according to `EdgeWeightMode`:

| Mode | Pair Weight $M_{uv}$ | Row Normalization $s^+(u)$ |
|---|---|---|
| `AmountWeighted` | $\sum_{e \in E(u,v)} w_e$ | $\sum_{v \in V} M_{uv} = \sum_{e \in \delta^+(u)} w_e$ |
| `UnweightedMultigraph` | $|E(u,v)|$ | $\sum_{v \in V} M_{uv} = d^+(u)$ |
| `UnweightedSimple` | $\mathbb{I}[|E(u,v)| > 0]$ | $\sum_{v \in V} M_{uv} = |N^+(u)|$ |

(If `allow_self_loops == false`, $M_{uu} = 0$.) The row-stochastic transition matrix $\mathbf{P} \in \mathbb{R}^{n \times n}$ on non-dangling rows is:
$$P_{uv} = \begin{cases} \dfrac{M_{uv}}{s^+(u)} & \text{if } s^+(u) > 0, \\ 0 & \text{if } s^+(u) = 0. \end{cases}$$
Let $\mathbf{a} \in \{0, 1\}^n$ be the dangling-node indicator vector with $a_u = \mathbb{I}[s^+(u) = 0]$.

### 4.2 Teleportation, Dangling Mass & Stationary Risk Vector

Fix damping factor $\alpha \in (0, 1)$ (default $\alpha = 0.85$), personalization vector $\mathbf{v} \in \Delta^{n-1}$ ($\sum_{i=0}^{n-1} v_i = 1, v_i \ge 0$), and dangling redistribution vector $\mathbf{d} \in \Delta^{n-1}$:

- **Global PageRank** (Page et al. 1999):
  $$\mathbf{v} = \frac{1}{n}\mathbf{1}, \qquad \mathbf{d} = \frac{1}{n}\mathbf{1}.$$
- **Personalized PageRank (PPR) Risk Propagation** (Haveliwala 2002): Given a non-empty seed set of flagged/suspicious accounts $\mathcal{S} = \{(u_k, \omega_k)\}_{k=1}^K$ with $\omega_k > 0$:
  $$v_i = \begin{cases} \dfrac{\omega_k}{\sum_{j=1}^K \omega_j} & \text{if } i = u_k \in \mathcal{S}, \\ 0 & \text{otherwise}, \end{cases}$$
  with configurable `DanglingPolicy`:
  - `DanglingPolicy::Personalization` (default; exact NetworkX `pagerank` convention): $\mathbf{d} = \mathbf{v}$.
  - `DanglingPolicy::Uniform`: $\mathbf{d} = \frac{1}{n}\mathbf{1}$.

Define the irreducible, aperiodic Markov transition matrix (Google matrix):
$$\mathbf{G} = \alpha\left(\mathbf{P} + \mathbf{a}\mathbf{d}^\top\right) + (1 - \alpha)\mathbf{1}\mathbf{v}^\top.$$
Since $\mathbf{G}$ is row-stochastic and $\alpha \in (0, 1)$, $\mathbf{G}$ has a unique stationary probability vector $\mathbf{r}^* \in \Delta^{n-1}$ satisfying the fixed-point equation:
$$\mathbf{r}^* = \mathbf{G}^\top \mathbf{r}^* = \alpha \mathbf{P}^\top \mathbf{r}^* + \alpha\left(\mathbf{a}^\top \mathbf{r}^*\right)\mathbf{d} + (1 - \alpha)\mathbf{v}.$$

Equivalently, writing $\tilde{\mathbf{P}} = \mathbf{P} + \mathbf{a}\mathbf{d}^\top$ (which is strictly row-stochastic with spectral radius $\rho(\tilde{\mathbf{P}}) = 1$), $\rho(\alpha \tilde{\mathbf{P}}^\top) = \alpha < 1$, yielding the exact resolvent and Neumann series:
$$\mathbf{r}^* = (1 - \alpha)\left(\mathbf{I} - \alpha \tilde{\mathbf{P}}^\top\right)^{-1}\mathbf{v} = (1 - \alpha)\sum_{k=0}^\infty \alpha^k \left(\tilde{\mathbf{P}}^\top\right)^k \mathbf{v}.$$
In AML risk propagation, $r^*_j$ equals the $(1-\alpha)$-discounted expected probability that illicit funds originating at flagged seeds $\mathcal{S}$ and flowing proportionally along outgoing payment volumes arrive at account $j$.

### 4.3 Power Iteration, Contraction Guarantee & Precision Control

Starting from $\mathbf{r}^{(0)} = \frac{1}{n}\mathbf{1}$ (or $\mathbf{r}^{(0)} = \mathbf{v}$), iterate:
$$\delta^{(t)} = \sum_{u \in \mathcal{D}} r_u^{(t)}, \qquad r_j^{(t+1)} = \alpha \sum_{u \in N^-(j)} P_{uj}\, r_u^{(t)} + \alpha \delta^{(t)} d_j + (1 - \alpha) v_j \quad (\forall j \in V).$$

**Theorem (Banach $L_1$ Contraction & Exact Stopping Bound):**  
Because $\tilde{\mathbf{P}}^\top$ is column-stochastic, $\|\tilde{\mathbf{P}}^\top \mathbf{x}\|_1 \le \|\mathbf{x}\|_1$ for all $\mathbf{x} \in \mathbb{R}^n$. Therefore, for all $t \ge 0$:
$$\|\mathbf{r}^{(t+1)} - \mathbf{r}^*\|_1 = \alpha \left\|\tilde{\mathbf{P}}^\top(\mathbf{r}^{(t)} - \mathbf{r}^*)\right\|_1 \le \alpha \|\mathbf{r}^{(t)} - \mathbf{r}^*\|_1,$$
and by the triangle inequality, the true fixed-point error is bounded strictly in terms of the observable step residual $\Delta^{(t+1)} = \|\mathbf{r}^{(t+1)} - \mathbf{r}^{(t)}\|_1$:
$$\|\mathbf{r}^{(t+1)} - \mathbf{r}^*\|_1 \le \frac{\alpha}{1 - \alpha} \Delta^{(t+1)}.$$

- **Convergence Criterion:** Stop at iteration $t+1$ when $\Delta^{(t+1)} \le \varepsilon$ (default $\varepsilon = 10^{-12}$). At $\alpha = 0.85$, $\frac{\alpha}{1-\alpha} \approx 5.667$, guaranteeing true error $\|\mathbf{r}^{(t+1)} - \mathbf{r}^*\|_1 \le 5.67 \times 10^{-12} \ll 10^{-10}$ (well within the $10^{-10}$ parity target!).
- **Mass Conservation:** At each iteration, $\delta^{(t)}$ and every inner product $\sum_{u \in N^-(j)} P_{uj} r_u^{(t)}$ are accumulated with Neumaier summation, followed by exact $L_1$ normalization $\mathbf{r}^{(t+1)} \leftarrow \mathbf{r}^{(t+1)} / \|\mathbf{r}^{(t+1)}\|_1$ so $\|\mathbf{r}^{(t)}\|_1 = 1$ to within $10^{-15}$.

### 4.4 Deterministic Multi-Threaded Pull-Based SpMV

Precompute collapsed CSC arrays `(col_offsets, col_sources, col_probs)` storing $(u, P_{uj})$ for every target vertex $j \in V$. Partition $V$ into $P$ contiguous vertex blocks $[j_p, j_{p+1})$ and execute pull-based SpMV across threads using `std::thread::scope`. Each thread writes exclusively to its disjoint slice `r_next[j_p..j_{p+1}]` and returns its partial $L_1$ residual and partial dangling mass, which are summed in fixed block order $p = 0, \dots, P-1$. Result is **bit-identical** across any thread count.

**Complexity:** $O(K_{\mathrm{iter}}(V + E_{\mathrm{unique}}) / P)$ wall-clock time, where $K_{\mathrm{iter}} \le \lceil \ln(\varepsilon(1-\alpha)/2) / \ln\alpha \rceil$ ($\approx 183$ for $\alpha = 0.85, \varepsilon = 10^{-12}$); memory $O(V + E_{\mathrm{unique}})$.

**Edge Cases:**
- $V = 0$: return `Err(AmlgraphError::EmptyGraph)`.
- $E = 0$ (all vertices dangling): converges in 1 iteration to $\mathbf{r}^* = \alpha \mathbf{d} + (1 - \alpha)\mathbf{v}$ (which equals $\mathbf{v}$ when $\mathbf{d} = \mathbf{v}$).
- $\alpha \notin (0, 1)$, non-finite seed weight, empty seed set for PPR, or $\sum \omega_k \le 0$: return `Err(AmlgraphError::InvalidParameter { ... })`.

---

## 5. Benford's Law Forensic Suite (Nigrini 2012)

### 5.1 Theoretical Distribution (Newcomb 1881; Benford 1938; Hill 1995)

For a positive real transaction amount $x > 0$, define its base-10 mantissa $m(x) = \log_{10}(x) - \lfloor \log_{10}(x) \rfloor \in [0, 1)$ and significand $S(x) = 10^{m(x)} \in [1, 10)$. Under Hill's (1995) base-invariance theorem, random samples from heterogeneous scale-mixture distributions obey $m(x) \sim \mathrm{Uniform}[0, 1)$, giving $P(S(x) \le s) = \log_{10}(s)$ and exact theoretical probabilities for the three canonical Nigrini (2012) tests:

1. **First-Digit Test ($D_1 \in \{1, 2, \dots, 9\}$, $K = 9$, $\nu = 8$):**
   $$p_1(d) = \log_{10}\!\left(1 + \frac{1}{d}\right), \qquad d \in \{1, \dots, 9\}.$$
2. **Second-Digit Test ($D_2 \in \{0, 1, \dots, 9\}$, $K = 10$, $\nu = 9$):**
   $$p_2(d) = \sum_{k=1}^{9} \log_{10}\!\left(1 + \frac{1}{10k + d}\right), \qquad d \in \{0, \dots, 9\}.$$
3. **First-Two-Digits Test ($D_{12} \in \{10, 11, \dots, 99\}$, $K = 90$, $\nu = 89$):**
   $$p_{12}(d) = \log_{10}\!\left(1 + \frac{1}{d}\right), \qquad d \in \{10, \dots, 99\}.$$

### 5.2 Exact IEEE-754 Digit Extraction & Scope Filtering

Naive floating-point extraction `floor(x / 10^floor(log10(x)))` suffers boundary misclassification near exact powers of $10$ (e.g., `x = 1000.0` or `x = 0.001` due to binary representation error in $10^{-3}$). Our specification requires exact decimal significand extraction:

1. **Filtering:** Reject non-finite values (`NaN`, `±Inf`) and zero (`x == 0.0`). Negative amounts are either excluded (default `exclude_negative = true`) or converted via $|x|$ (`use_absolute_value = true`), with exact audit counts (`total_input`, `used_count`, `excluded_non_positive`, `excluded_below_min`, `excluded_non_finite`).
2. **Minimum Magnitude Filter:** Following Nigrini (2012, Ch. 4), an optional `min_value: Option<f64>` (default `None` for general positive amounts, or `Some(10.0)` when replicating Nigrini's exact $D_2$/$D_{12}$ accounting filter excluding amounts $< \$10$) may be configured.
3. **Decimal Significand Normalization:** For valid $x > 0$, obtain exact decimal digits from IEEE-754 shortest/12-significant-digit scientific representation (or precomputed exact `POW10` division/multiplication with decimal rounding at the 12th significant digit), yielding integer $D_{12} \in \{10, \dots, 99\}$, from which $D_1 = \lfloor D_{12} / 10 \rfloor \in \{1, \dots, 9\}$ and $D_2 = D_{12} \bmod 10 \in \{0, \dots, 9\}$. For exact single-significant-digit values such as `5.0`, the second decimal digit is `0`, yielding $D_1 = 5, D_2 = 0, D_{12} = 50$.

### 5.3 Goodness-of-Fit Statistics, DOF & Nigrini Conformity Thresholds

Given $N = \sum_{d \in \mathcal{D}} O_d > 0$ valid observations, empirical proportions $\hat{p}_d = O_d / N$, and expected counts $E_d = N p_d$:

1. **Pearson's Chi-Square Statistic (Exact DOF $\nu = K - 1$):**
   $$\chi^2 = \sum_{d \in \mathcal{D}} \frac{(O_d - E_d)^2}{E_d}, \qquad \nu = K - 1 \in \{8, 9, 89\}$$
   with exact upper-tail p-value:
   $$p_{\chi^2} = Q\!\left(\frac{\nu}{2},\; \frac{\chi^2}{2}\right) = \frac{1}{\Gamma(\nu/2)} \int_{\chi^2/2}^{\infty} t^{\nu/2 - 1} e^{-t}\,dt$$
   computed to $< 10^{-14}$ accuracy via Section 8.4.

2. **Nigrini Mean Absolute Deviation (MAD)** (Nigrini 2012, Chapter 7, Table 7.1):
   $$\mathrm{MAD} = \frac{1}{K} \sum_{d \in \mathcal{D}} \left|\hat{p}_d - p_d\right|.$$
   Unlike $\chi^2$ (whose power grows linearly in $N$, causing "excess power" rejection on large real ledgers with $N > 10{,}000$), MAD is scale-invariant in $N$. Conformity is classified strictly according to Nigrini (2012, Table 7.1):

   | Test | $K$ | Close Conformity | Acceptable Conformity | Marginally Acceptable | Nonconformity |
   |---|---:|---|---|---|---|
   | First Digit ($D_1$) | 9 | $[0.0000,\; 0.0060]$ | $(0.0060,\; 0.0120]$ | $(0.0120,\; 0.0150]$ | $> 0.0150$ |
   | Second Digit ($D_2$) | 10 | $[0.0000,\; 0.0080]$ | $(0.0080,\; 0.0100]$ | $(0.0100,\; 0.0120]$ | $> 0.0120$ |
   | First-Two Digits ($D_{12}$) | 90 | $[0.0000,\; 0.0012]$ | $(0.0012,\; 0.0018]$ | $(0.0018,\; 0.0022]$ | $> 0.0022$ |

3. **Individual Digit $Z$-Statistic with Continuity Correction** (Nigrini 2012, Eq. 7.2):
   For each digit bin $d \in \mathcal{D}$:
   $$Z_d = \begin{cases} \dfrac{\left|\hat{p}_d - p_d\right| - \frac{1}{2N}}{\sqrt{\dfrac{p_d(1 - p_d)}{N}}} & \text{if } \left|\hat{p}_d - p_d\right| > \dfrac{1}{2N}, \\[10pt] 0 & \text{otherwise}, \end{cases}$$
   with two-sided normal p-value $p_{Z,d} = \mathrm{erfc}(Z_d / \sqrt{2})$ and signed excess $\Delta_d = \hat{p}_d - p_d$. In AML structuring audits, elevated positive spikes at $D_{12} \in \{95, 96, 97, 98, 99\}$ indicate sub-$\$10{,}000$ threshold avoidance.

4. **Mantissa Arc Test** (Alexander 2009; Nigrini 2012, Chapter 5):
   Map each mantissa $m_i = \log_{10}(x_i) - \lfloor \log_{10}(x_i) \rfloor$ onto the unit circle at angle $\theta_i = 2\pi m_i$:
   $$\bar{C} = \frac{1}{N}\sum_{i=1}^N \cos(2\pi m_i), \qquad \bar{S} = \frac{1}{N}\sum_{i=1}^N \sin(2\pi m_i), \qquad L_2 = \bar{C}^2 + \bar{S}^2.$$
   Under $H_0: m_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Uniform}[0, 1)$, the Rayleigh test statistic satisfies $2 N L_2 \xrightarrow{d} \chi^2_2$, yielding exact asymptotic p-value $p_{\mathrm{arc}} = \exp(-N L_2)$. We also report the sample mean mantissa $\bar{m}$ (theoretical $0.5$), unbiased sample variance $s_m^2$ (theoretical $1/12 \approx 0.083333$), and Order-of-Magnitude span $\mathrm{OOM} = \log_{10}(\max x / \min x)$ (Nigrini recommends $\mathrm{OOM} \ge 3$).

5. **Log-Likelihood Ratio ($G$-Test) & Sum-of-Digits Diagnostic:**
   $$G = 2 \sum_{d \in \mathcal{D}, O_d > 0} O_d \ln\!\left(\frac{O_d}{E_d}\right), \qquad p_G = Q\!\left(\frac{\nu}{2},\; \frac{G}{2}\right).$$

**Complexity:** Single linear pass $O(N)$ time, $O(1)$ working memory (fixed-size arrays of lengths 9, 10, and 90).

---

## 6. Multi-Threaded Isolation Forest (Liu, Ting & Zhou 2008)

### 6.1 Problem Formulation

Given a feature matrix $\mathbf{X} \in \mathbb{R}^{N \times p}$ with rows $\mathbf{x}_0, \dots, \mathbf{x}_{N-1} \in \mathbb{R}^p$ (all entries finite `f64`), the Isolation Forest (iForest; Liu, Ting & Zhou 2008, 2012) isolates anomalies directly via random axis-aligned binary space partitioning without estimating a parametric density or pairwise distance matrix. Because anomalies are *few and different*, they require significantly fewer random splits to isolate than normal interior points.

### 6.2 Isolation Tree (`iTree`) Construction

Fix hyperparameters:
- Ensemble size $T \ge 1$ (default $T = 200$).
- Subsample size $\psi = \min(\psi_{\text{cfg}}, N)$ with $\psi \ge 2$ (default $\psi_{\text{cfg}} = 256$).
- Height limit $h_{\max} = \lceil \log_2 \psi \rceil$ (default $8$ for $\psi = 256$; configurable override allowed).
- Master PRNG seed $S_0 \in \{0, \dots, 2^{64}-1\}$.

For each tree $t \in \{0, \dots, T-1\}$:
1. Derive an independent deterministic PRNG stream $\mathrm{RNG}_t = \mathrm{Xoshiro256++}(\mathrm{SplitMix64}(S_0 \oplus t))$ (Section 8.5).
2. Draw an index subsample $I_t \subset \{0, \dots, N-1\}$ of size $\psi$ **without replacement** using partial Fisher-Yates (or Floyd's algorithm when $\psi \ll N$, running in $O(\psi)$ time and $O(\psi)$ memory without allocating an $O(N)$ permutation array!).
3. Recursively construct `build_itree(I, depth, h_max)`:
   - **Termination:** If $\text{depth} \ge h_{\max}$ or $|I| \le 1$, return `External { size: |I| }`.
   - **Active Feature Selection:** Collect non-degenerate dimensions $\mathcal{Q} = \{q \in \{0, \dots, p-1\} : x_{q,\min}(I) < x_{q,\max}(I)\}$ where $x_{q,\min}(I) = \min_{i \in I} X_{i,q}$ and $x_{q,\max}(I) = \max_{i \in I} X_{i,q}$. If $\mathcal{Q} = \emptyset$ (all points in $I$ are identical), return `External { size: |I| }`.
   - **Random Axis Split:** Sample $q \sim \mathrm{Uniform}(\mathcal{Q})$ via unbiased Lemire sampling. Draw $u \sim \mathrm{Uniform}[0, 1)$ (exact 53-bit mantissa) and set:
     $$s = x_{q,\min}(I) + u \cdot \big(x_{q,\max}(I) - x_{q,\min}(I)\big).$$
     *IEEE-754 Strict Partition Guard:* Because $u = 0$ (or catastrophic cancellation when $x_{q,\max} - x_{q,\min}$ is at ULP scale) could yield $s = x_{q,\min}(I)$, enforce strict separation: if $s \le x_{q,\min}(I)$, advance $s \leftarrow \min(x_{q,\min}(I).\text{next\_up}(), x_{q,\max}(I))$. Then $I_L = \{i \in I : X_{i,q} < s\}$ and $I_R = \{i \in I : X_{i,q} \ge s\}$ are guaranteed **both non-empty** ($|I_L| \ge 1, |I_R| \ge 1$).
   - **In-Place Partition:** Partition slice `I` in place into `I_L` and `I_R` in $O(|I|)$ time, allocate flat arena node indices (cache-local `Vec<IsolationNode>` with zero per-node heap allocation), and recurse on `(I_L, depth + 1)` and `(I_R, depth + 1)`.

### 6.3 Path Length, Unsuccessful BST Adjustment & Anomaly Score

When a point $\mathbf{x} \in \mathbb{R}^p$ traverses tree $t$ and terminates at an external leaf of depth $e_t(\mathbf{x})$ holding $n_{\text{leaf}} = \text{size} \ge 1$ unsplit subsampled points, its **path length** is (Liu, Ting & Zhou 2008, Algorithm 3):
$$h_t(\mathbf{x}) = e_t(\mathbf{x}) + c(n_{\text{leaf}})$$
where $c(n)$ is the average unsuccessful search path length in a Binary Search Tree of $n$ elements (Preiss 1999; Liu, Ting & Zhou 2008, Eq. 1):
$$c(n) = \begin{cases} 2 H(n - 1) - \dfrac{2(n - 1)}{n}, & n > 2, \\[8pt] 1, & n = 2, \\[6pt] 0, & n \le 1. \end{cases}$$
Two explicit modes for the harmonic number $H(k)$ are supported via `HarmonicMode`:
1. **`HarmonicMode::EulerMascheroni` (default, matching Liu et al. 2008 Eq. 1 & scikit-learn):**
   $$H_{\mathrm{EM}}(k) = \ln(k) + \gamma, \qquad \gamma = 0.577215664901532860606512090082402431.$$
2. **`HarmonicMode::ExactHarmonic`:**
   $$H_{\mathrm{exact}}(k) = \sum_{j=1}^{k} \frac{1}{j}$$
   evaluated with Neumaier summation, eliminating the $O(1/(2k))$ Euler-Maclaurin approximation error at small leaf counts ($n \in \{3, \dots, 20\}$).

Across all $T$ trees, let the ensemble mean path length be:
$$E[h(\mathbf{x})] = \frac{1}{T} \sum_{t=0}^{T-1} h_t(\mathbf{x})$$
accumulated in deterministic tree order $t = 0, \dots, T-1$ via Neumaier summation. The normalized **anomaly score** (Liu, Ting & Zhou 2008, Eq. 2) is:
$$s(\mathbf{x}, \psi) = 2^{-\frac{E[h(\mathbf{x})]}{c(\psi)}} \in (0, 1].$$

**Asymptotic Decision Properties:**
- As $E[h(\mathbf{x})] \to 0$, $s(\mathbf{x}, \psi) \to 1$ (definite anomaly).
- As $E[h(\mathbf{x})] \to c(\psi)$, $s(\mathbf{x}, \psi) \to 0.5$ (typical observation).
- As $E[h(\mathbf{x})] \to \psi - 1$, $s(\mathbf{x}, \psi) \to 0$ (deep normal interior).
- Given an optional contamination rate $\eta \in (0, 0.5)$ or explicit score threshold $\tau_s \in (0, 1)$, accounts with $s(\mathbf{x}_i, \psi) \ge \tau_s$ are flagged as anomalies.

### 6.4 Deterministic Multi-Threaded Execution & Complexity

- **Training:** Partition tree IDs $0 \dots T$ across $P$ worker threads via `std::thread::scope`. Because tree $t$ owns an independent PRNG stream $\mathrm{RNG}_t$ and reads `&FeatureMatrix` immutably, the resulting vector of $T$ `IsolationTree`s is **bit-identical** for all $P \ge 1$.
- **Scoring:** Partition row indices $0 \dots N$ into $P$ contiguous chunks across `std::thread::scope`, writing scores to disjoint mutable output slices.
- **Complexity:**
  - Training: $O\!\left(\frac{T \psi \log \psi}{P}\right)$ wall-clock time (independent of $N$ via Floyd's $O(\psi)$ subsampling!), $O(T \psi)$ memory (at most $2\psi - 1$ nodes per tree).
  - Scoring: $O\!\left(\frac{N T \log \psi}{P}\right)$ wall-clock time, $O(N)$ output memory.

---

## 7. Integrated AML Account Feature Vector (Weber et al. 2019 Paradigm)

Following the graph-forensic feature construction principle of Weber et al. (2019) — combining local transactional activity with structural network topology and risk-propagation signals — `features.rs` constructs a deterministic $V \times 16$ `FeatureMatrix` per account $v \in V$ suitable for direct Isolation Forest scoring:

| Index | Feature | Definition |
|---:|---|---|
| 0 | `log_out_degree` | $\ln(1 + d^+(v))$ |
| 1 | `log_in_degree` | $\ln(1 + d^-(v))$ |
| 2 | `log_out_volume` | $\ln(1 + s^+(v))$ |
| 3 | `log_in_volume` | $\ln(1 + s^-(v))$ |
| 4 | `net_flow_imbalance` | $\dfrac{s^+(v) - s^-(v)}{s^+(v) + s^-(v) + 10^{-12}} \in [-1, 1]$ |
| 5 | `counterparty_concentration` | $\dfrac{|N^+(v) \cup N^-(v)|}{\max(1,\; d^+(v) + d^-(v))} \in [0, 1]$ |
| 6 | `log_mean_out_amount` | $\ln(1 + \bar{w}^+(v))$ (0 if $d^+(v) = 0$) |
| 7 | `log_std_out_amount` | $\ln(1 + \hat{\sigma}_w^+(v))$ (unbiased Welford, 0 if $d^+(v) < 2$) |
| 8 | `log_mean_in_amount` | $\ln(1 + \bar{w}^-(v))$ (0 if $d^-(v) = 0$) |
| 9 | `fan_in_structuring_count` | Count of fan-in structuring-window transactions at $v$ |
| 10 | `fan_out_structuring_count` | Count of fan-out structuring-window transactions at $v$ |
| 11 | `max_structuring_intensity` | $\max(\sigma_{\text{fan-in}}(v), \sigma_{\text{fan-out}}(v))$ |
| 12 | `cycle_participation` | $\ln(1 + \text{cycle\_count}(v))$ |
| 13 | `layering_participation` | $\ln(1 + \text{layering\_count}(v))$ |
| 14 | `log_pagerank` | $\log_{10}(10^{-15} + r_{\mathrm{PR}}(v))$ |
| 15 | `log_ppr_risk` | $\log_{10}(10^{-15} + r_{\mathrm{PPR}}(v))$ (or local Benford $D_1$ MAD when no seeds provided) |

Optional column z-score standardization uses Welford unbiased mean and sample standard deviation ($ddof = 1$), setting constant columns ($\hat{\sigma}_j = 0$) cleanly to $0.0$ without division by zero.

---

## 8. Numerical Stability, Special Functions & PRNG Specification

### 8.1 Neumaier Compensated Summation (Neumaier 1974)

To eliminate $O(N \epsilon_{\text{mach}})$ catastrophic cancellation in long graph weight sums, PageRank inner products, and path-length averages, every summation uses Neumaier's improved Kahan-Babuška recurrence:
```text
sum = 0.0, c = 0.0
for x in stream:
    t = sum + x
    if |sum| >= |x|:
        c += (sum - t) + x
    else:
        c += (x - t) + sum
    sum = t
return sum + c
```
Worst-case error is $O(\epsilon_{\text{mach}} \sum |x_i|)$, independent of $N$ for $N \ll 1/\epsilon_{\text{mach}}$.

### 8.2 Welford Online Mean & Unbiased Variance (Welford 1962)

For streaming transaction amounts $x_1, \dots, x_n$:
$$\mu_k = \mu_{k-1} + \frac{x_k - \mu_{k-1}}{k}, \qquad M_{2,k} = M_{2,k-1} + (x_k - \mu_{k-1})(x_k - \mu_k)$$
yielding exact sample variance $s^2 = M_{2,n} / (n - 1)$ for $n \ge 2$ (and population variance $M_{2,n} / n$ when requested), avoiding the catastrophic subtraction $\sum x_i^2 - (\sum x_i)^2 / n$.

### 8.3 Log-Sum-Exp Stabilization

For any finite vector $\mathbf{z} \in \mathbb{R}^K$ with $m = \max_k z_k$:
$$\mathrm{LSE}(\mathbf{z}) = \begin{cases} -\infty & \text{if } m = -\infty, \\ m + \ln\!\left(\sum_{k=1}^K \exp(z_k - m)\right) & \text{otherwise}, \end{cases}$$
evaluated with Neumaier summation of $\exp(z_k - m)$, guaranteeing overflow-free and underflow-safe log-likelihoods.

### 8.4 Special Functions for Exact Chi-Square & Normal p-Values

1. **Log-Gamma $\ln \Gamma(z)$ (Lanczos 1964, $g = 7, N = 9$):**
   For $z > 0$:
   $$\Gamma(z + 1) = \sqrt{2\pi}\left(z + g + \frac{1}{2}\right)^{z + 1/2} e^{-(z + g + 1/2)} A_g(z), \qquad A_g(z) = c_0 + \sum_{k=1}^{8} \frac{c_k}{z + k}$$
   with Godfrey (2001) IEEE-754 double-precision coefficients achieving relative error $< 2 \times 10^{-15}$ for all $z \ge 0.5$ (and Euler reflection $\Gamma(z)\Gamma(1-z) = \pi / \sin(\pi z)$ for $0 < z < 0.5$).
2. **Regularized Incomplete Gamma Functions $P(a, x)$ and $Q(a, x) = 1 - P(a, x)$ ($a > 0, x \ge 0$):**
   - For $x = 0$: $P(a, 0) = 0, Q(a, 0) = 1$.
   - For $0 < x < a + 1$: **Power series expansion** for $P(a, x)$:
     $$P(a, x) = e^{-x + a \ln x - \ln \Gamma(a)} \sum_{k=0}^{\infty} \frac{x^k}{a(a+1)\cdots(a+k)}$$
     iterated until $|\text{term}_k| < \text{sum} \cdot 10^{-15}$, then $Q(a, x) = 1 - P(a, x)$.
   - For $x \ge a + 1$: **Modified Lentz continued fraction** (Lentz 1976; Press et al. 2007) for $Q(a, x)$:
     $$Q(a, x) = e^{-x + a \ln x - \ln \Gamma(a)} \cdot \cfrac{1}{x + 1 - a - \cfrac{1(1-a)}{x + 3 - a - \cfrac{2(2-a)}{x + 5 - a - \cdots}}}$$
     with tiny pivot floor $10^{-30}$, iterated until $|\Delta_k - 1| < 10^{-15}$, then $P(a, x) = 1 - Q(a, x)$.
   - **Chi-Square Survival Function:** For $\chi^2 \ge 0$ and $\nu > 0$, $p = Q(\nu / 2,\; \chi^2 / 2)$.
3. **Complementary Error Function $\mathrm{erfc}(x)$ & Standard Normal Two-Sided p-Value:**
   Using the exact identity $\mathrm{erfc}(x) = Q(1/2, x^2)$ for $x \ge 0$ and $\mathrm{erfc}(x) = 2 - Q(1/2, x^2)$ for $x < 0$, every normal p-value $p(z) = \mathrm{erfc}(|z| / \sqrt{2})$ inherits $< 10^{-14}$ accuracy with zero additional approximation tables.

### 8.5 Deterministic Zero-Dependency PRNG & Unbiased Sampling

- **Seeder (`SplitMix64`, Steele, Lea & Flood 2014):**
  Updates state $z \leftarrow z + \mathtt{0x9e3779b97f4a7c15}$, mixes via MurmurHash3 finalizer shifts $(30, 27, 31)$ and multipliers $(\mathtt{0xbf58476d1ce4e5b9}, \mathtt{0x94d049bb133111eb})$. Used to expand a 64-bit master seed into 256-bit state and to derive independent per-tree seeds via `SplitMix64(master_seed ^ (stream_id.wrapping_mul(0x9e3779b97f4a7c15)))`.
- **Generator (`Xoshiro256++`, Blackman & Vigna 2021):**
  Period $2^{256} - 1$, passes BigCrush and PractRand, linear-free output scrambler $\mathrm{rotl}(s_0 + s_3, 23) + s_0$.
- **Exact 53-Bit Uniform `f64` in $[0, 1)$:**
  $$u = (\text{next\_u64}() \gg 11) \cdot 2^{-53}.$$
- **Unbiased Bounded Integers in $[0, n)$ (Lemire 2019):**
  128-bit multiply-high rejection sampling (`u128::from(x) * u128::from(n)`), completely eliminating modulo bias.
- **Subsampling Without Replacement (`sample_without_replacement(n, k)`):**
  Floyd's exact $O(k)$ algorithm (Bentley & Floyd 1987) with deterministic ordering (or partial Fisher-Yates when $k > n/4$), ensuring $O(\psi)$ Isolation Forest subsampling even when $N = 10^6$ and $\psi = 256$.

---

## 9. Academic & Regulatory References

1. **Nigrini, M. J. (2012).** *Benford's Law: Applications for Forensic Accounting, Auditing, and Fraud Detection*. John Wiley & Sons, Hoboken, NJ. (Chapter 4: First-Two-Digits filtering; Chapter 5: Mantissa Arc Test; Chapter 7, Table 7.1 & Eq. 7.2: MAD conformity thresholds and $Z$-statistic).
2. **Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008).** Isolation Forest. *Proceedings of the 2008 Eighth IEEE International Conference on Data Mining (ICDM)*, Pisa, Italy, pp. 413–422.
3. **Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2012).** Isolation-Based Anomaly Detection. *ACM Transactions on Knowledge Discovery from Data (TKDD)*, 6(1), Article 3, pp. 1–39.
4. **Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019).** Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics. *KDD Workshop on Anomaly Detection in Finance (ADF 2019)*, arXiv:1908.02591.
5. **Page, L., Brin, S., Motwani, R., & Winograd, T. (1999).** The PageRank Citation Ranking: Bringing Order to the Web. *Stanford InfoLab Technical Report 1999-66*.
6. **Haveliwala, T. H. (2002).** Topic-Sensitive PageRank. *Proceedings of the 11th International Conference on World Wide Web (WWW)*, pp. 517–526.
7. **Johnson, D. B. (1975).** Finding All the Elementary Circuits of a Directed Graph. *SIAM Journal on Computing*, 4(1), 77–84.
8. **Newcomb, S. (1881).** Note on the Frequency of Use of the Different Digits in Natural Numbers. *American Journal of Mathematics*, 4(1), 39–40.
9. **Benford, F. (1938).** The Law of Anomalous Numbers. *Proceedings of the American Philosophical Society*, 78(4), 551–572.
10. **Hill, T. P. (1995).** A Statistical Derivation of the Significant-Digit Law. *Statistical Science*, 10(4), 354–363.
11. **Alexander, J. (2009).** Remarks on the Use of Benford's Law. *Case Western Reserve University Working Paper* (Mantissa Arc Test).
12. **Neumaier, A. (1974).** Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen. *Zeitschrift für Angewandte Mathematik und Mechanik (ZAMM)*, 54(1), 39–51.
13. **Welford, B. P. (1962).** Note on a Method for Calculating Corrected Sums of Squares and Products. *Technometrics*, 4(3), 419–420.
14. **Lanczos, C. (1964).** A Precision Approximation of the Gamma Function. *SIAM Journal on Numerical Analysis*, Series B, 1(1), 86–96.
15. **Lentz, W. J. (1976).** Generating Bessel Functions in Mie Scattering Calculations Using Continued Fractions. *Applied Optics*, 15(3), 668–671.
16. **Blackman, D., & Vigna, S. (2021).** Scrambled Linear Pseudorandom Number Generators. *ACM Transactions on Mathematical Software (TOMS)*, 47(4), Article 36, pp. 1–32.
17. **Steele, G. L., Lea, D., & Flood, C. H. (2014).** Fast Splittable Pseudorandom Number Generators. *ACM SIGPLAN Notices (OOPSLA)*, 49(10), 453–472.
18. **Lemire, D. (2019).** Fast Random Integer Generation in an Interval. *ACM Transactions on Modeling and Computer Simulation (TOMACS)*, 29(1), Article 3, pp. 1–12.
19. **Bentley, J., & Floyd, R. (1987).** Programming Pearls: A Sample of Brilliance. *Communications of the ACM*, 30(9), 754–757.
20. **Bank Secrecy Act / FinCEN Regulations:** 31 U.S.C. § 5313 (Reports on Domestic Coins and Currency Transactions), 31 U.S.C. § 5324 (Structuring Transactions to Evade Reporting Requirement Prohibited), and 31 C.F.R. § 1010.311 (Filing Obligations for Reports of Transactions in Currency).
