# Prediction and exposure follow-up

The run used the original frozen Cora fit (seed 107), 12 fixed held-out roots and the 0.05 maximum class-probability-deviation cutoff. The follow-up protocol was fixed after the original results and before the new draws. Timestamps and hashes are in `server_receipt.txt`. The original protocol and the new follow-up have separate inferential status.

## Recompute the tables and Figure 6

Place the prediction files together and run the commands from their directory. Replace `/path/to/artifact` with the base distribution's `artifact` directory (containing `audit`, `revision` and `prior`). Use Python, NumPy and SciPy for the analysis, and Matplotlib for the figure.

```sh
python interpret_prediction.py --artifact /path/to/artifact --draws prediction_draws.npz --run prediction_run.json --output recomputed
python plot_service_event_intervals.py --data recomputed/shift_precision.json --output recomputed/service_event_intervals.pdf
```

The analysis reads the archived root/fit blocks, service audit observations and temporal-replay summaries. It checks the archived service-draw files and fresh observation archive against their SHA-256 digests. The prediction metrics are computed from saved draws without PyTorch, the native kernel or model weights. The native intervals use 32 panel-block means with 31 degrees of freedom. Shift comparisons use independent two-sample Welch intervals with standard errors from both sets of panel-block means. The three four-comparison families (original ordinary versus direct, original native versus direct, and follow-up native versus original direct) use separate Holm adjustments. The single fresh [2,8] enriched ordinary-versus-direct check was selected after inspection of the original results. The simultaneous direct intervals shown in the figure are the original four-comparison Hoeffding–Bonferroni bounds.

## Observation and summary files

- `prediction_protocol.md` describes the frozen follow-up settings.
- `prediction_run.json` gives the root order, fanout and policy order, counts, package versions, CPU affinity, graph/checkpoint/source hashes and observation digest.
- `prediction_draws.npz` contains the fresh raw outputs. The `native` array has axes fanout × policy × root × paired replicate × mode. The mode order is singleton, merged. Entries are binary event indicators. The `explicit` array contains the unweighted ordinary event difference (merged minus singleton) for enriched [2,8], and `explicit_exposure` contains its Boolean exposure indicator. The `conditional` array contains the conditional difference already multiplied by the exact root exposure. Each of these three arrays has axes root × replicate. The `q` and `roots` vectors are in the same root order. Stored values are on the probability scale.
- `shift_precision.json` gives the new and original fixed-panel shifts, interval widths, pairwise contrasts, multiplicity adjustments and the explicit exposure check. Shift estimates, standard errors and interval endpoints are in percentage points. Exposure is a probability.
- `exposure_effects.json` contains unrounded graph/schedule effects, the exposure-weighted conditional effect, relative discrepancy change, the three cross-schedule ratios and the email replay comparisons. Squared-discrepancy shifts are in their native units. Multiplication by one million yields the micro-units in the supplementary table.
- `root_variances.csv` gives all 128 citation-graph root–fit–fanout cells. Empty variance ratios denote cells lacking a positive exposure or estimated positive conditional variance. The root floor is the population reciprocal-exposure lower bound where defined. The block variances and their ratio are estimates.
- `plot_service_event_intervals.py` uses `shift_precision.json` to draw `service_event_intervals.pdf`. The direct series uses simultaneous bounds and both native series use pointwise intervals.

## Rerun the forward evaluations

With the base artifact and original model files in place, the following command runs the experiment from scratch in a separate output directory. The runner validates the original graph and checkpoint against the archived sampling-audit manifest. It expects `prior/round2/inputs/cora.tgz` and `prior/round2/results/cora_107_model.pt` under the supplied artifact root. Use the base release instructions to obtain the hash-matched inputs and weights. The reference execution used Linux x86_64, Python 3.12.3, NumPy 2.5.4, CPU PyTorch 2.7.1 and pyg-lib 0.5.0+pt27cpu. The archived imports briefly select logical CPUs 6 and 4, so the unmodified runner requires those CPUs in the permitted affinity mask. A single Torch thread and logical CPU 4 were used for the reported follow-up.

```sh
python fresh_prediction.py --artifact /path/to/artifact --output fresh --cpu 4
python interpret_prediction.py --artifact /path/to/artifact --draws fresh/prediction_draws.npz --run fresh/prediction_run.json --output fresh/recomputed
```

The native experiment uses 4,096 fresh paired replicates at each of the original 48 root/fanout/policy cells. The additional enriched [2,8] check uses 65,536 fresh ordinary and 65,536 fresh direct pairs per root. Its ordinary sampler generates actual companion IDs under the enriched law. The direct sampler uses the original finite exposure table. Both use the archived shared-prefix model evaluator.
