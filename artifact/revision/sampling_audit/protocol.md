# Prospective revision protocol: native sampling and request-level diagnostics

Frozen before collecting any revision outcomes, 24 November 2026. This is a local prospective specification, not external preregistration. Keep all selected roots, estimates, negative findings and timing blocks. The revision is separate from prior artifacts.

## Primary question and practical scale

For the existing frozen Cora model with initialization 107, compare singleton directional first-discovery inference with a merged batch containing the same root. The **primary service event** is `max_c |P_c(sampled) - P_c(full)| > 0.05`: a declared probability-fidelity check, not a claim about calibrated uncertainty or user harm. The primary estimand is the batch-minus-singleton probability of this event. A change of **one percentage point (0.01)** is the prespecified practical scale in either direction. Do not choose the threshold after inspecting predictions.

Secondary/exploratory outcomes are squared Euclidean probability discrepancy (to match the earlier study), disagreement with the full-graph argmax, and the event that maximum class probability is at least 0.8 (an illustrative confidence policy, not a validated service policy). Report the 95th percentile of L-infinity discrepancy descriptively. No task-accuracy or training claim.

## Fixed inputs and roots

Read the unchanged prior Cora input and frozen model107 checkpoint. Use the same held-out half-per-class split (seed17019). Choose12 fresh roots uniformly without replacement, seed2026112404, from held-out vertices of degree8–20 excluding all roots in the prior native pilot and the previous conditional audit. Selection cannot depend on the new model outputs. If fewer than12 remain, keep all and report it. These inference statements condition on this graph, fit and selected panel; root-specific intervals describe simulation uncertainty, not generalization over unseen graphs or fits.

Use two fanout schedules `[8,2]` and `[2,8]`, batch size32 and two request laws:

- Uniform:31 uniformly selected distinct IDs other than the root.
- Neighbor-enriched: first select one root neighbor uniformly, then30 distinct other IDs uniformly from all IDs excluding the root and that compulsory neighbor. This declares a correlated workload; it is not asserted to model measured production traffic.

## Exact event and bounds

Let N=n−1, d=root degree, h=number of neighbors with unequal effective budgets, s=clipped first fanout, b=31. T is the number of eligible vertices in the root's sampled neighborhood and J the number also co-requested. T has hypergeometric(d,h,s) law. Under uniform traffic J|T=t has hypergeometric(N,t,b) law. Under neighbor-enriched traffic its law is the mixture of hypergeometric(N−1,t,b−1) with weight(d−t)/d and 1+hypergeometric(N−1,t−1,b−1) with weight t/d. Validate both tables by independent exact subset enumeration on small populations.

Under the shared-prefix coupling all metrics have identical outputs if J=0. Hence total variation between the two output laws is at most q=Pr(J>0), and a [0,1] event-probability shift is at most q in absolute value. Squared discrepancy has bound q·(1+||P_full||²−2min(P_full)). Verify empirical paired event changes never occur outside exposure; the theorem, not a sample maximum, establishes the bound.

## Matched native audit

For each root/schedule/workload run1024 independent replicates of the installed native `pyg_lib` backend for singleton, merged and disjoint modes. Companion sets are redrawn each replicate. Randomize the three mode execution orders; reset to a per-replicate torch seed for a variance-reducing pairing, without claiming identical samples or an independent-request joint law. Every native mode uses the same frozen weights and input projections and evaluates the full sampled graph. Preserve all four metrics and L-infinity distances per draw. Compare these native marginals and differences with the analytical law simulator using the same input, target and outcomes. Wide native intervals are reported as inconclusive, not proof of equivalence.

The simulator uses16384 ordinary paired draws per cell for marginal/tail comparisons, and32768 direct conditional draws in32 blocks for event shifts. The primary panel estimate averages the12 fixed roots. Four primary panel contrasts (two schedules×two workloads) use two-sided tests with Holm adjustment. Report pointwise95% simulation intervals and Bonferroni98.75% intervals for jointly interpreting the±0.01 practical band. Root intervals and secondary outcomes are explicitly exploratory. A non-significant test is not an equivalence result.

The existing four-node native motif is re-executed in this revision, with1024 draws per sampler/fanout/seed-set combination. Preserve native disjoint results and distinguish this exact small construction from fresh-traffic model evidence.

## Matched-time estimation experiment

On the first4 selected roots and both schedules/workloads, compare direct conditional sampling, an unconditional estimator that skips zero-exposure neural evaluations, and vectorized rejection sampling until a fixed number of exposed events. Conditional and rejection estimators both multiply their accepted-event average by known q. Rejection proposals use the full exposure table, skip neural work on rejected proposals and record proposal counts.

For each cell/method calibrate using an independent stream, select a fixed draw count estimated to take0.10seconds, and freeze that count for20 independent timing blocks. Calibration draws are discarded. Fixed draw counts avoid bias from stopping on a value-dependent wall clock. Randomize method order inside each block. Record actual elapsed time, event-generation time, neural-evaluation time, proposals and accepted/evaluated samples. Report variance×mean elapsed time, not equal-draw variance alone. Equal budgets are approximate: show actual mean/min/max timings and ratios, all unfavorable outcomes, and uncertainty from20 independent block estimates. Precompute common event tables and frozen projections equally for all methods; disclose that timing scope. Use the original squared-discrepancy outcome for this estimator-efficiency comparison, with the service event retained as an additional recorded coordinate.

## Resources, provenance and outputs

New server directory [private path omitted]; CPU4, one Torch/BLAS thread, existing [private path omitted]. Follow the existing server rules. No credential values enter logs or output. Save protocols, script/data/model hashes, package versions, selected roots, compressed per-draw observations, all timing blocks, exact-table verification and analysis. Do not change the main manuscript; write results and limitations in this folder's `manuscript.md` for integration.
