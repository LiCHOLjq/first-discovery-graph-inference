# Exact arithmetic and theorem audit

Date: 2026-11-24. This audit was implemented independently of `native_study.py`; it imports only Python's standard library and neither imports that study nor reads its results. It validates a stated mathematical model, not the compiled PyG binary. Official-backend evidence is maintained separately by the parent experiment.

## Executed exact checks

Command: `python linear_variance_audit.py`.

Local runtime was 1.117 seconds with Python 3.11.14 on Windows. The script and machine-readable results are `linear_variance_audit.py` and `linear_variance_audit_results.json`. The JSON includes the script SHA-256.

| Check | Executed coverage | Result |
|---|---|---|
| Two-layer variance formula | 442 graph/fanout/seed-batch configurations, 4,856 complete root/child subset outcomes | All mean, total variance, conditional variance, variance of conditional mean, and variance-change differences are exactly zero as rational numbers. |
| Direction of variance change | Unequal fanouts in both directions, equal fanouts, full fanout, degree clipping, one and multiple co-seeds, and non-neighbor co-seeds | 101 strictly negative, 101 strictly positive, 240 zero differences; all agree with formula and sign prediction. |
| Constant-fanout invariance | All 64 loop-free directed graphs on 3 vertices; one additional 4-node shared-path/cycle graph; one additional self-loop graph; fanouts 1, 2 and full; 1–4 layers; all per-node sample subsets and all root-containing seed extensions | 13,424 exact pathwise comparisons passed under a common per-node-sample coupling. Uses a nonlinear local update with self state. |
| Nonconstant-fanout converse construction | 9 schedules, 2–5 layers, unequal finite/full budgets, differences at depths 1–3, and identity prefixes where needed | All exact singleton and augmented laws differ, with the predicted disjoint support. |

No sampling tolerance or floating-point error threshold was used. Fractions serialize as strings such as `17/36`. The timing is a local audit measurement, not a systems speedup.

## Definitions for the invariance theorem

Let `G=(V,E)` be a finite homogeneous simple directed graph. An edge `u→v` carries a message from `u` into `v`; `N(v)` is the set of incoming neighbors. Self-loops are permitted for the invariance theorem. Let the model have exactly `L>=1` synchronous message-passing layers and the sampler exactly `L` outward expansion steps.

Let `k=(k_0,...,k_{L-1})`, where each budget is a strictly positive integer or infinity (full fanout). At expansion depth `j`, independently for every newly discovered vertex `v`, choose a uniform subset of `N(v)` of size `min(k_j,|N(v)|)` without replacement. A vertex is expanded at most once, at its first discovery depth. All seed IDs are marked discovered at depth 0. Keep only the sampled directed edges. This specifies the intersecting first-discovery sampling semantics; it does not assert that every library sampler follows them.

Apply a fixed deterministic local message-passing model to the sampled graph:

\[
h_v^{t+1}=F_t\!\left(h_v^t,
\{\!\{h_u^t:(u,v)\in E_{\rm sample}\}\!\},z_v\right).
\]

Here `z_v` may contain fixed original-graph attributes, but cannot depend on other batch members or newly created global batch statistics. The layer function can be nonlinear and can normalize over the destination's sampled incoming neighbors. It cannot inspect edges outside that local incoming row, sampled outdegrees, or a global pooling statistic. Features and parameters remain fixed.

The required property is marginal seed-extension consistency: for every root `r` and seed set `B` containing `r`, the law of `h_r^L` using `{r}` equals its law using `B`. This is not equality of realized outputs under the same integer PRNG seed, and it is not equality to full-neighborhood evaluation. Nor does it claim that independently evaluated roots have the same joint distribution as jointly evaluated roots.

## Theorem: a universal characterization

Under the definitions above, the fanout schedule guarantees marginal seed-extension consistency for **every graph, feature assignment and local model** if all its entries are equal (including the all-full schedule). Conversely, if `L>=2` and some entry differs from `k_0`, the schedule does not provide that universal guarantee. The counterexample can be a directed acyclic graph and a linear model with identity and mean layers.

Equivalently, within this specified sampler family, universal consistency holds exactly for constant schedules. For a fixed graph, unequal budgets can still be effectively identical because of degree clipping. The theorem is therefore not an assertion that every unequal schedule changes every root's distribution.

### Sufficiency, including multiple paths and cycles

For a common constant budget `k`, independently preselect one uniform subset `S_v` of `N(v)` per vertex. These choices define a fixed random directed graph `Q` containing edges `u→v` whenever `u∈S_v`. This coupling has the correct sampling law because discovering `v` depends only on already expanded vertices, before `S_v` is revealed; global deduplication prevents a second draw for `v`.

For any seed set `B`, the sampler simply performs a breadth-first incoming exploration in `Q`. Every vertex at sampled distance less than `L` from `B` has its complete incoming row in `Q` revealed. With singleton `{r}`, every edge that can participate in an incoming walk of length at most `L` ending at `r` is therefore revealed when needed: its destination lies at distance at most `L-1` from `r`. An augmented seed set can only reveal extra rows of `Q`.

By induction over synchronous model layers, the value of `h_r^L` is determined by those revealed rows, initial features and fixed local attributes. Extra rows outside the root's `L`-step causal computation cannot influence this value. Consequently the singleton and augmented outputs are identical for every realization of `Q`, and hence have the same law.

Multiple paths merely reach the same preselected `S_v`. Cycles cause a hidden state to be used at several model layers, but they do not require a new sample under this particular first-discovery contract. Every relevant finite walk is still covered by the distance argument. Thus acyclicity or a tree neighborhood is **not** required. A per-layer resampling contract is a different object and would require a different coupling.

### Necessity as a counterexample to a universal claim

Choose `j` with `1<=j<L` and `k_j != k_0`. Let the directed path `u→v_{j-1}→...→v_1→r` have length `j`, each non-`u` path vertex having just one incoming neighbor. Attach `d` incoming leaves to `u`. Choose `d=max(k_0,k_j)` if both budgets are finite; if one is infinite, choose `d` greater than the finite one. Assign feature 1 to exactly one leaf and feature 0 everywhere else.

Under singleton `{r}`, `u` is first discovered at depth `j`. Under `{r,u}`, it is a depth-0 seed. Thus one run averages all `d` leaves, yielding exactly `1/d`, while the other averages a uniform `m<d` subset, yielding 0 or `1/m`. These laws differ.

Use identity updates for the first `L-j-1` model layers, followed by `j+1` mean-neighbor updates. This ensures that the differing leaf mean travels down the path to `r` exactly at layer `L`. All path edges are retained because all budgets are positive and each path node has degree 1. This proves the lack of a universal guarantee for the given schedule.

The construction uses ordinary finite scalar features and no normalization, training, BatchNorm or random model parameters. Its TV distance is 1 because of disjoint discrete supports, but that metric alone should not be interpreted as a large numerical prediction error.

### Scope exclusions

- Zero fanouts can shut off paths and introduce degenerate consistent schedules; they are excluded from the iff statement.
- If model depth and sampler depth differ, only the relevant computation and expansion depth can be used; the statement above fixes both at `L`.
- Induced/bidirectional graph completion may add edges not in `Q`; this proof does not cover it.
- A GCN that derives two-sided normalization from the sampled graph can depend on outgoing degrees outside a destination's sampled row; it is outside this operator class. Fixed original-graph weights are different and may be permitted.
- Correlated sampling between distinct nodes, with-replacement sampling, heterogeneous edge types, temporal constraints, global batch statistics and distributed backend changes are not established by this theorem.
- Equality for all model/feature choices is much stronger than equality for a particular trained model; constant features or zero weights may mask a sampling-kernel change.

## Independent two-layer variance derivation

For the scalar variance result, additionally assume no self-loop at the root, positive degree for the root and each of its neighbors, two mean-only layers, no self weights or activation, and independent vertex samples. Directed cycles elsewhere and overlapping leaf identities are allowed because the first-layer inputs are fixed scalar features. The script tests such cycles and overlaps.

Let `d=d_r`, `s=min(k_0,d)`, and let `A` be the uniformly sampled root-neighbor subset. For each neighbor `u`, let `mu_u` be its full-neighborhood mean and `S_u^2` its population variance with denominator `d_u-1` (zero at degree 1). Its effective sample count `m_u` is `min(k_0,d_u)` if `u∈B` and `min(k_1,d_u)` otherwise. The first-layer sample mean `Z_u` has mean `mu_u` and variance `tau_u^2=(1/m_u-1/d_u)S_u^2`.

Conditional on `A`, independent samples at distinct `u` give

\[
E[Y_r\mid A]=s^{-1}\sum_{u\in A}\mu_u,
\qquad \operatorname{Var}(Y_r\mid A)=s^{-2}\sum_{u\in A}\tau_u^2.
\]

Writing `S_mu^2` for the variance of the `mu_u` across all `d` root neighbors, total variance gives

\[
\operatorname{Var}(Y_r)=\left(\frac1s-\frac1d\right)S_\mu^2
+\frac1{sd}\sum_{u\in N(r)}\left(\frac1{m_u}-\frac1{d_u}\right)S_u^2.
\]

Subtracting singleton from augmented execution leaves only the co-seed terms. This proves the formula in `batch_contract.md`. Each of the two total-variance terms was checked separately against subset enumeration; a cancellation of two formula errors cannot explain the passing total.

The no-root-self-loop restriction matters for this simple derivation: if the root selects itself, the random variable `Z_r` is built from the same root sample `A`, so the stated independence argument fails. The invariance theorem above does not need that restriction. Empty-neighbor aggregation can be defined as zero, but that convention requires separate handling and is not included in the formula test cases.
