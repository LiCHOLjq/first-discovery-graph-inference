# Preserving Single-Request Output Distributions in Batched First-Discovery Neighbor Sampling

This repository contains the experiment implementations, retained measurements and figure source for the accompanying paper. The smallest complete check needs Python 3.11+ and NumPy. Downloads, learned parameters and model inference are unnecessary for that check.

## Verify the observed results

From the repository root, in an environment with NumPy installed:

~~~sh
python verify_public.py
~~~

The checker verifies SHA-256 digests, the 1,620-record execution matrix, paired memory reductions from 180 worker measurements, root-specific estimates from all 48 archived Monte Carlo cells, the four simultaneous confidence intervals, and certificate totals across the chronological trace and its 20 shuffled orderings. These checks operate on finite recorded experiments.

## Rebuild figures and analyses

Use a separate working copy for regeneration. Historical programs write derived figures and summaries next to their inputs. Install NumPy, SciPy and Matplotlib in a local Python environment (the original figure renderer was Matplotlib 3.10.9).

| Output or question | Command from the repository root | Evidence |
|---|---|---|
| Two sampling diagrams | `python figures/draw_sampling_schematics.py` | Four-vertex construction and shared neighbor prefixes |
| Work versus latency | `python artifact/batch/analyze.py` followed by `python artifact/batch/plot_results.py` | 108 configurations with five seed indices and three methods |
| Fixed-companion variance and controls | `python artifact/prior/round2/analyze.py`, `python artifact/prior/round2/uncertainty_audit.py`, then `python artifact/prior/round2/plot_results.py` | Saved Cora and CiteSeer prediction draws and per-context moments |
| Service-event and matched-time estimates | `python artifact/revision/sampling_audit/analyze.py` | 48 Cora draw archives and 960 calibrated timing blocks |
| Unequal-budget memory, service intervals, temporal coverage | `python figures/plot_archived_results.py` | Five paired draws in each of 12 configurations, four Cora panels, 129 active trace days |
| Exact finite-graph checks | `python artifact/prior/round2/linear_variance_audit.py --output checked_formula.json` | Exact rational enumeration, with no data or numerical-library dependency |

The two original plotting programs write into their own study directories. All seven published vector figures are collected in `figures/`. For raw and derived file definitions, public upstream data, and the full native rerun commands, see [Reproducing the experiments](artifact/REPRODUCE.md) and [Data sources and distribution scope](DATA_SOURCES.md).

This repository packages published experiments for inspection. Timing and memory observations refer to the recorded single-thread CPU implementation. Conditional simulations quantify fixed-panel Monte Carlo uncertainty. The email replay measures coverage of a structural guarantee.
