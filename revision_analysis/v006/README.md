# Reanalysis of archived graph-inference measurements

The three scripts reproduce the fixed-companion analysis, the timestamped batching sensitivity analysis, and CPU stage timings. They use the observations at [commit 537a2d0](https://github.com/LiCHOLjq/first-discovery-graph-inference/tree/537a2d031ceb68360099d8f73cf70e5e528d225f). The inputs for the graph and email workloads come from the upstream archives listed with SHA-256 hashes in [inputs.json](https://github.com/LiCHOLjq/first-discovery-graph-inference/blob/537a2d031ceb68360099d8f73cf70e5e528d225f/inputs.json).

## Reproduction

Use Python 3.11 or later and NumPy. From a repository checkout containing this directory at `revision_analysis/v006/`, run the commands below. When using the separate analysis ZIP, place its contents at that path in a checkout of the baseline commit. The input preparation step downloads the specified public archives. To reuse local copies, replace `--download` with `--from-dir /path/to/archives`. The analysis commands then run offline.

```sh
python -m pip install numpy==2.4.0
python prepare_inputs.py --download cora.tgz citeseer.tgz email-Eu-core-temporal.txt.gz
python revision_analysis/v006/prediction/prediction_reanalysis.py --repo . --output reproduced/prediction
python revision_analysis/v006/replay/replay_deadlines.py artifact/inputs/email-Eu-core-temporal.txt.gz reproduced/replay_deadlines.json
python revision_analysis/v006/timing/summarize_stage_timings.py artifact/batch/raw_results.json > reproduced/stage_timings.json
```

The output directory is created by the first analysis command. Compare the four regenerated CSVs and the two JSON reports with the copies in the corresponding directories here. Prediction analyses use NumPy. The replay and timing scripts use the standard library.

## Prediction and exposure

The input records are in `artifact/prior/round2/results/` and `artifact/revision/sampling_audit/`. For the first experiment, the script reconstructs eight targets per citation graph and the sets of 31 uniformly drawn companions fixed across the 1,024 native samples for each target and fanout. It checks the recorded targets and uses both frozen fits (seeds 107 and 211). At fanouts [8,2], seven of eight Cora target sets and all eight CiteSeer sets had zero structural exposure. The empirical median ratios of batch to singleton covariance trace were 1.00380 and 1.01093. The exact exposures and the estimated ratios are in `fixed_exposure.csv` and `fixed_trace_ratios.csv`.

The second experiment uses the archived observations on 12 Cora roots, two unequal fanout schedules and two companion policies. A fidelity failure occurs when the largest absolute difference in class probabilities from full-graph inference exceeds the specified cutoff. At the prespecified cutoff of 0.05, three of four conditional-simulator simultaneous 95% bounds and two of four native pointwise 95% Monte Carlo intervals fell within the prespecified band of ±1 percentage point for the difference in failure rates. `primary_intervals.csv` gives these results. `threshold_sensitivity.csv` uses the ordinary simulator's retained distances for the primary cutoff and exploratory cutoffs of 0.025 and 0.10. Each row uses 16,384 paired draws per root. The pointwise intervals quantify Monte Carlo uncertainty on the fixed panel.

## Timestamped replay

The script builds historical contacts from the first half of the SNAP email-Eu-core temporal time span and replays the second half in timestamp order. It caps batches at 32 events, coalesces repeated senders within a batch and credits each original event once. It compares dispatch at the cap or day boundary with additional first-event deadlines of 300 s and 60 s. Among the same 89,111 events, the structural zero-exposure certificate covered 22,994, 49,054 and 72,946, respectively (25.80%, 55.05% and 81.86%). In the same order, median modeled wait to dispatch was 492 s, 180 s and 60 s. These are consequences of the stated dispatch rules. `replay_deadlines.json` also reports batch counts, batch spans, and wait quantiles.

## CPU timings

The script verifies all 1,620 method records against their three underlying repetitions in `artifact/batch/raw_results.json`. The detailed comparison fixes CiteSeer, 512 roots, hidden width 128 and outward fanouts [8,2]. Each stage is summarized by its median across five draw-level medians. Positive paired differences denote milliseconds saved by count-key reuse. Against cached disjoint execution, the paired median total differences were −0.063 ms for random requests and +0.686 ms for local requests. Against generic common-subexpression elimination, they were +1.310 and +1.235 ms. Across all 540 draw pairs, the geometric mean disjoint/count-key ratio was 1.0062 and the median generic/count-key ratio was 1.0834. `stage_timings.json` retains both ratio summaries for each comparator, the absolute stage timings and the per-draw total differences.
