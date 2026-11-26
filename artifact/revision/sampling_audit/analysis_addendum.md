# Analysis clarification before inspecting outcome estimates

The native phase has completed and its progress log has shown only structural exposure probabilities and runtime, not prediction/event outcomes. Before reading any outcome estimates, supplement the prospective analysis as follows.

Use a distribution-free Hoeffding interval for the primary practical-band comparison, rather than relying on a zero empirical Monte Carlo variance when an event is rare. For R=12 roots, n=32768 conditional draws per root and known exposure probabilities q_r, the fixed-panel weighted estimator has independent summands with range width 2q_r/(Rn). At per-comparison alpha=.0125 its radius is sqrt(2 log(2/alpha) sum_r q_r² /(R²n)). Bonferroni gives at least95% simultaneous coverage over the4 primary contrasts. This may be conservative. Retain pointwise t intervals for simulation precision as initially specified.

Report L-infinity95th-percentile intervals using binomial order-statistic ranks. They describe marginal tails for each fixed root and mode, not simultaneous coverage over all roots. Native-versus-simulator marginal checks use the four metrics,48 cells and3 native modes, totaling576 checks; apply Holm across these exploratory compatibility checks. Non-rejection is not equivalence. None of these choices was made after inspecting an outcome estimate.
