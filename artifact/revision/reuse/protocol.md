# G2 revision: unequal-budget reuse and complete-pipeline memory

Status: frozen before revision benchmark data collection, 2026-11-24. This is a targeted follow-up to the earlier batch study, not a new sampler or a new claim of generic CSE.

## Question and scope

Measure whether the two effective first-discovery budgets actually coexist for the same vertex on real graphs, and whether exact hidden-state reuse changes complete inference cost after an already strong shared feature/projection cache. Both unequal fanouts `[8,2]` and `[2,8]` are mandatory. Three executions receive the same root list, vertex-keyed random orders, frozen weights, and identical tensor kernels: `disjoint_cache`, `generic_cse` (complete ordered-neighbor-row signature), and `count_key` (vertex/effective-count signature). All three already share unique input features and their first-layer linear projections; no benefit of that common cache is credited to hidden-state reuse.

## Frozen matrix and replication

* Graphs: Cora, CiteSeer, and SNAP Enron, with the preprocessing and input hashes inherited from `../../batch/study.py`. Enron uses seeded synthetic features and real topology; this is not an accuracy experiment.
* Root lists: 512 distinct requests, either uniform random or BFS-local, with five batch/sampling draws per graph and batch type. Root-list seeds are `170001+r`, and vertex-order draws are `190071+r`, for `r=0,...,4`. These are new seeds relative to the earlier benchmark. The same five lists are reused across the two fanouts; the 12 configuration cells are not 12 independent traffic populations.
* Hidden width 128, output width 7, same frozen seeded weights and float32 self-plus-neighbor mean/ReLU kernel as the earlier study.
* There are 60 paired budget instances and 180 fresh worker processes (one method per graph/type/fanout/draw). Block order and the three method orders within blocks are randomized by fixed seed `281124`. Workers execute sequentially, pinned to CPU 2, with one PyTorch/BLAS/OpenMP thread. No GPU.
* Keep every successful result and every failure log. A failed invocation is retried only after a diagnosed operational/code issue, with the amendment recorded. No configuration is dropped because of an unfavorable result.

## Conflict denominators

For each shared occurrence skeleton report: (a) all required first-layer occurrences, (b) all distinct vertices represented by those occurrences, (c) distinct vertices occurring in both root and non-self first-hop contexts, and (d) the subset of (c) whose clipped budgets `min(k0,degree)` and `min(k1,degree)` differ. Report (d)/(b), (d)/(c), (d)/512, and the number of occurrences belonging to (d) divided by (a). A vertex with degree at most 2 is not a genuine two-state conflict for these fanouts. Also report disjoint and unique state/message counts, feature rows, and bytes of the shared projection cache.

## Memory boundaries

Each worker starts in a new Python process. A separate preparation step converts the existing, hash-checked source datasets into local dense-feature/CSR arrays; this removes text-parser temporary allocations from inference. Graph/model/roots are resident inputs. After imports, loading, model creation, and generic matrix/index-add initialization, the worker collects garbage and requests glibc `malloc_trim(0)`. It records startup peak RSS and current resident RSS, then resets only its own RSS high-water mark by writing `5` to `/proc/self/clear_refs`. This kernel-supported operation sets `VmHWM` to current RSS; see [Linux proc documentation](https://www.kernel.org/doc/html/v6.15/filesystems/proc.html).

The measured cold pipeline then constructs fresh vertex orders, samples the occurrence skeleton, builds the shared feature/projection cache, constructs the method-specific plan, and runs forward. It records the kernel's `VmHWM` immediately after completion, before output serialization, repeated timings, or profiler use. Thus the reported pipeline peak includes resident graph/model, Python and NumPy planning, caches, and tensor execution. Also report peak minus pre-pipeline RSS (an RSS increment, not an exact allocation counter). Reconstruct the process peak through the end of inference as `max(startup VmHWM, pipeline VmHWM)`; this includes imports/loading but excludes later measurement diagnostics. The use of a high-water-mark reset and allocator trim is disclosed rather than labeling the metric a whole-job peak.

In a separate diagnostic phase in that same fresh worker, after timing results have been fixed, construct the same plan/cache and profile only the forward kernel using PyTorch CPU memory timelines (`profile_memory`, `record_shapes`, and `with_stack`). Save the timeline and report the maximum tracked live tensor bytes minus its preexisting tensor bytes. This forward allocation metric excludes Python/NumPy planning, the already-existing graph/model/cache, and profiler overhead; it is never substituted for full-pipeline RSS.

## Timing and equality

Record the first complete pipeline's cold stage times and total, including keyed order generation and input projection. Separately run five complete unprofiled pipelines in the same worker, each rebuilding orders, cache, and plan, and retain all stage times. Report the median of those five as warm-throughput timing, alongside the cold result. Do not time the profiler. Conflict bookkeeping is performed after the primary pipeline timing/RSS snapshot. Fresh-process memory repetitions are five paired graph draws, not five copies of the exact same batch.

Save the cold output array for each worker. Compare both reuse methods with `disjoint_cache` for every paired instance (`rtol=1e-5`, `atol=2e-6`), record maximum absolute errors and bitwise equality, and compare exact work counts between CSE and count keys. Any equality failure blocks a speed or memory claim for that instance and must be investigated. Preserve negative latency and RSS differences. Summaries include all 12 cells, medians over their five paired draws, and clearly labeled paired ratios; no significance claim from treating configurations as independent samples.

## Interpretation constraints

Shared vertex orders preserve each request's singleton sampling law, not the independent joint law across requests. Two-budget state signatures are for two-layer directional first-discovery sampling and the specified incoming local operator; they do not establish correctness for induced sampling, bidirectional rewrites, or two-sided GCN normalization. Generic CSE must have the same unique hidden states and messages as count keys. HAG can reuse strict subsets beyond whole-row equality. Keyed randomness and exact redundant-computation elimination are prior techniques, so runtime results concern this implementation and contract, not a new universal acceleration algorithm.

## Files and location

New remote directory: [private path omitted]. New files only; old experiments are read for inputs and never overwritten. Local directory: [local study directory]. Deliver raw per-process JSON, output arrays, memory timelines, schedule/provenance, aggregate JSON/CSV, and `manuscript.md`. The main manuscript is not edited by this task.
