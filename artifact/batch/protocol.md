# Protocol: exact reuse under per-request sampled-graph semantics

Registered before performance runs, 2026-11-24.

## Contract

Each root request follows a singleton first-discovery, without-replacement, two-hop sampler. Every vertex has an independent random neighbor order, keyed by `(replicate, vertex)`; requests share these orders. Within one request this has the complete singleton sampling law, since distinct vertices use independent orders and each vertex expands only once. Across requests, outputs are correlated. We preserve single-request marginals, not the joint law of independently sampled requests.

For two-layer local SAGE with self weights, a root's own first-layer state uses outward fanout `k0`. A non-root first-hop vertex uses `k1`; if a root self-loop is selected, the root state still uses `k0`. The exact reusable intermediate-state key is `(vertex, effective sample count)`, because every sample is a prefix of the same vertex's order. Full fanout and degree clipping are supported; empty means are zero. Different roots' states are never merged merely because their graph IDs agree.

## Implementations and strong controls

1. **Disjoint occurrence evaluation:** retain each root's necessary first-layer states, share vertex orders and input features/projections across the batch, but evaluate repeated intermediate states separately. Within-root self-loop state is deduplicated. This is already a trimmed two-layer computation, not a wasteful full sampled-graph forward at every layer.
2. **Generic exact CSE:** deduplicate by `(vertex, complete ordered sampled-neighbor tuple)`. This is a strong known-mechanism baseline, not asserted to be novel.
3. **Count-key specialization:** deduplicate by `(vertex, effective count)`, exploiting common ordered prefixes.

All use identical torch aggregation and matrix multiplication kernels and identical fixed weights. Every method gets the same batch-wide unique-feature cache and input projection cache. We do not attribute these shared savings to the proposed key. Report common sampling, planning, feature projection and forward times separately, and sum all components for the primary end-to-end comparison. Retain all random-batch cells, including slowdowns. Alternate method order to reduce drift.

## Data and matrix

Use Cora and CiteSeer real features/topology already downloaded in the preceding round (record file checksums), plus the SNAP Enron graph with declared synthetic 128-dimensional Gaussian features as a topology/performance test. Enron has no prediction-accuracy claim. Batches: random unique roots; BFS-local roots, with random restarts if needed. Sizes: 32, 128, 512. Fanouts: `[8,2]`, `[2,8]`, `[8,8]`. Hidden dimension: 32 and 128, output dimension 7. Five distinct batch/random-order replicates initially, at least three repeated timings per plan; increase only ambiguous cells. CPU affinity 2–3, torch and BLAS threads 1, new dedicated server directory.

## Correctness and metrics

Before timing, compare outputs of all three methods using the same per-vertex orders. Maximum absolute error must be below `2e-5` (float32) and allclose at `rtol=1e-5,atol=2e-6`. Independently verify tiny graphs including cycles/self-loops using scalar loops. Report first-layer state counts, first-layer sampled-message counts, unique feature rows, plan-array bytes, hidden-state bytes and edge-message scratch estimates. These analytic memory metrics are not RSS or measured allocator peaks and must be labeled accordingly.

Primary outcome is end-to-end latency relative to both strong baselines. Forward-only savings are secondary. Planning and common-cache costs must not be omitted. If generic CSE matches all sharing and latency, conclude that count-key reuse is a specialization of a known algorithm, not an independently novel optimization. A useful execution contract or theorem does not automatically establish a publication-ready new algorithm.

## Resources and provenance

Follow `实验服务器.txt`; use [private path omitted], CPU 2–3, one experiment process. Reuse the existing Python environment without changing global packages. Keep code, environment, checksums, raw CSV/JSON, negative results and reports. Download only public graph files; no messages are sent to others.
