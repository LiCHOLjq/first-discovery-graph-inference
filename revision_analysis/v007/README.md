# Fixed-fit verification, sampling follow-up and CPU measurements

This package accompanies *Preserving Single-Request Output Distributions in Batched First-Discovery Neighbor Sampling*. It releases the six original trained state dictionaries, a new fixed-panel Cora follow-up, a small-batch CPU benchmark, and an email-replay certificate benchmark. The original observation archive identifies the exact inputs, graph preparation, model architecture and experiment implementations.

## 1. Identify the inputs and check the release

Use the checkout containing this directory for the revision package. Use an independent worktree at commit **537a2d031ceb68360099d8f73cf70e5e528d225f** for the original observations. The earlier sensitivity analyses and Figure 5 exposure check are available at **04d4fea30b2f58aa77b3dadd53d1bcc0341b52af**. [Original observations](https://github.com/LiCHOLjq/first-discovery-graph-inference/tree/537a2d031ceb68360099d8f73cf70e5e528d225f) · [Earlier analyses](https://github.com/LiCHOLjq/first-discovery-graph-inference/tree/04d4fea30b2f58aa77b3dadd53d1bcc0341b52af/revision_analysis/v006)

The following Linux shell commands run from the **repository root** in a checkout containing `revision_analysis/v007/`. Point `PYTHON` at the desired interpreter, or use `python` in an activated environment. A fresh working directory keeps generated outputs separate from the released observations.

~~~sh
V007="$PWD/revision_analysis/v007"
WORK="$(mktemp -d)"
BASE="$WORK/observations"
ART="$BASE/artifact"
OUT="$WORK/results"
PYTHON=python
mkdir -p "$OUT/derived" "$OUT/inputs"
git worktree add --detach "$BASE" 537a2d031ceb68360099d8f73cf70e5e528d225f
"$PYTHON" "$V007/verify_release.py" --repo "$BASE"
~~~

The verifier uses the standard library. It checks the revision file hashes, all files in the original observation manifest, and the six checkpoint hashes recorded in that original release. Each checkpoint is an author-trained state dictionary of tensor parameters for the two-layer model. No upstream graph files are redistributed here. The paired Cora/CiteSeer files have seeds 107 and 211; the two Amazon Computers files use the same seeds. `models/fit_accuracy.json` contains held-out counts and accuracies.

## 2. Recompute analyses from saved measurements

The saved-data path uses Python 3.11+, NumPy, SciPy and Matplotlib. The study used NumPy 2.5.4, SciPy 1.18.1 and Matplotlib 3.10.9. On this path, CPU timing records, raw Cora event flags, estimator draws and per-root outputs are read from files. The two timing and native inference experiments need not be repeated to check these summaries.

~~~sh
"$PYTHON" "$BASE/verify_public.py"
"$PYTHON" "$V007/perf/reanalyze_performance.py" "$ART/batch/raw_results.json" \
  "$ART/revision/reuse/worker_measurements.json" "$OUT/archive_performance.json" \
  --small-batches "$V007/perf/small_batch_measurements.json"
"$PYTHON" "$V007/prediction/interpret_prediction.py" --artifact "$ART" \
  --draws "$V007/prediction/prediction_draws.npz" --run "$V007/prediction/prediction_run.json" \
  --output "$OUT/derived"
"$PYTHON" "$V007/prediction/plot_service_event_intervals.py" \
  --data "$OUT/derived/shift_precision.json" --output "$OUT/service_event_intervals.pdf"
~~~

The performance script validates stored timing repetitions and tensor-peak accounting. The prediction script writes `exposure_effects.json`, `root_variances.csv` and `shift_precision.json`. The latter regenerates Figure 6. `prediction/prediction_protocol.md` records the follow-up design. The NPZ contains numerical arrays that support reanalysis of the new native and simulation results. The replay JSON includes raw index-build measurements, timing quantiles for each complete pass, all 20 shuffled control counts, event-level certificate transition totals, and the exact degree-boundary checks.

## 3. Acquire upstream graphs and install the matching fits

The original [data-source guide](https://github.com/LiCHOLjq/first-discovery-graph-inference/blob/537a2d031ceb68360099d8f73cf70e5e528d225f/DATA_SOURCES.md) gives LINQS, Stanford SNAP and Amazon Computers provenance and terms. The byte-checked paths for the new experiments are shown here. A local cache of matching upstream archives can replace direct downloading by substituting `--from-dir /path/to/cache` for `--download`.

~~~sh
"$PYTHON" "$BASE/prepare_inputs.py" cora.tgz citeseer.tgz amazon_verified.npz email-Eu-core-temporal.txt.gz --download
"$PYTHON" "$V007/verify_release.py" --repo "$BASE" --install-weights
cp "$ART/batch/inputs/cora.tgz" "$ART/batch/inputs/citeseer.tgz" "$OUT/inputs/"
cp "$ART/audit/amazon_verified.npz" "$OUT/inputs/"
~~~

The installer uses the six paths in the original `checkpoint_hashes.json`: four citation models go into `artifact/prior/round2/results/`, and the two Amazon fits into `artifact/audit/`. Already matching files are reused. The utility stops on any conflicting file. The three copies under `$OUT/inputs` simply give the accuracy script a common source directory.

## 4. Re-evaluate the fits and repeat the measurements

The original native environment was Linux x86_64, CPython 3.12.3, PyTorch 2.7.1+cpu, pyg-lib 0.5.0+pt27cpu and PyG 2.7.0. The original [native installation instructions and version list](https://github.com/LiCHOLjq/first-discovery-graph-inference/blob/537a2d031ceb68360099d8f73cf70e5e528d225f/artifact/REPRODUCE.md) give the CPU package indexes. In that guide, run repository-relative installation commands from the worktree root. Use the recorded environment for comparisons of frozen computations.

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PYTHON" "$V007/models/verify_fits.py" --repo "$BASE" --inputs "$OUT/inputs" \
  --weights "$V007/models/weights" --output "$OUT/fit_accuracy.json"

"$PYTHON" "$V007/perf/benchmark_small_batches.py" "$ART/batch" \
  "$OUT/new_small_batch_measurements.json" --cpu 2
"$PYTHON" "$V007/perf/reanalyze_performance.py" "$ART/batch/raw_results.json" \
  "$ART/revision/reuse/worker_measurements.json" "$OUT/fresh_performance_check.json" \
  --small-batches "$OUT/new_small_batch_measurements.json"

"$PYTHON" "$V007/replay/replay_certificate_audit.py" "$ART/inputs/email-Eu-core-temporal.txt.gz" \
  "$OUT/new_replay_certificate_audit.json" --cpu 8 --passes 11

"$PYTHON" "$V007/prediction/fresh_prediction.py" --artifact "$ART" --cpu 4 --output "$OUT/fresh_prediction"
"$PYTHON" "$V007/prediction/interpret_prediction.py" --artifact "$ART" \
  --draws "$OUT/fresh_prediction/prediction_draws.npz" --run "$OUT/fresh_prediction/prediction_run.json" \
  --output "$OUT/fresh_derived"
~~~

The small-batch and replay programs record machine-specific latency and memory observations. The native Cora endpoint depends on the matching seed-107 weights and sampler build. The original small-batch module requests logical CPUs 2 and 3 during import. The prediction modules request logical CPUs 6 and 4 before processing the selected runtime core. Linux cpusets must permit these affinity settings. The reference benchmark used logical CPU 2 for small-batch execution, 4 for native follow-up and 8 for replay timing. A different host, scheduling policy or library build can change timings and native stochastic outputs. Exact archive verification uses the released bytes; retraining creates a separate fit.
