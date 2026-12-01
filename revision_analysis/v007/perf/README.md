# CPU execution costs and memory

The two JSON files answer different questions. `archive_performance.json` summarizes the original 108-configuration timing matrix and the 12-configuration unequal-budget memory follow-up. `small_batch_measurements.json` contains a subsequent controlled CiteSeer benchmark and two additional equal-budget forward-memory measurements.

## Recompute the archived summaries

The input files are in the [public observation release](https://github.com/LiCHOLjq/first-discovery-graph-inference/tree/537a2d031ceb68360099d8f73cf70e5e528d225f). With Python 3.11 or later, from this directory set `REPO` to the checkout of the release and run:

```sh
python reanalyze_performance.py "$REPO/artifact/batch/raw_results.json" "$REPO/artifact/revision/reuse/worker_measurements.json" reproduced_performance.json --small-batches small_batch_measurements.json
```

The script recovers each time from its three timed executions and checks the archive's stored median. For each schedule it reports both the geometric mean of 36 configuration medians and the geometric mean over all 180 draw pairs. The approximate interval for the full matrix treats each of the five shared replicate indices as one block: average 108 log time ratios per block, calculate a two-sided Student interval on the five means, and exponentiate. It describes variation on the fixed grid and machine under an independence assumption between seed blocks; the experiment provides no replication across benchmark sessions. The optional small-batch check recomputes the six timing summaries from all stored repetitions and checks the live-byte sequences used for the six method-specific memory peaks.

All twelve paired memory summaries use the median of five percentage savings relative to matched disjoint runs. A separate field reports the percentage obtained by dividing two independently summarized medians. The forward-to-RSS percentage uses those two disjoint medians from separate profiling passes. Across the twelve configurations it ranges from 1.13% to 3.56%.

## Repeat the controlled benchmark

Use Linux with the CPU-only PyTorch environment from the observation release. The recorded run used Python 3.12.3, PyTorch 2.7.1+cpu, NumPy 2.5.4 and one thread pinned to CPU 2 on an Intel Xeon w9-3475X. The archived executor sets an initial affinity to CPUs 2 and 3 when imported. Run it in an allocation permitting those logical processors. Prepare the checksum-verified upstream CiteSeer archive using the baseline repository's `prepare_inputs.py`, for example by running `python prepare_inputs.py --download citeseer.tgz` from the repository root. Then, from this directory:

```sh
PYTHONDONTWRITEBYTECODE=1 python benchmark_small_batches.py "$REPO/artifact/batch" reproduced_small_batches.json --cpu 2
```

The runner checks the SHA-256 of the original executor and graph archive before reading the graph. It uses outward fanouts [8,2], hidden width 128 and 3, 7 or 32 distinct roots selected uniformly or by breadth-first search. Within each of the six configurations, all three methods share 20 root/order draws. Root seeds are 210001–210020, and order seeds are 220001–220020. Each draw starts with an untimed output comparison, then measures all three methods in each of nine randomized rounds. All 120 untimed method triplets agreed byte for byte. The JSON retains method order, state counts, and all four phase times and total time per execution. The exact timings, timestamps, and whole-file checksum will vary on a repeat run.

For the two equal-budget memory controls, the runner uses 512 roots, width 128, [8,8], root seed 70001 and order seed 90071 as in the earlier forward-only controls. After a forward warm-up and garbage collection, it profiles one separate pass and saves the entire sequence of tracked live CPU tensor bytes. Incremental peak equals the maximum live bytes minus the initial tracked bytes. This phase follows timing, and the profiling overhead is outside the latency results. The controls reduce the incremental peak by 32.71% (random) and 78.28% (local) relative to disjoint execution on the selected batches.
