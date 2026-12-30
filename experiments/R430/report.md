## R430 — PASS
Cloud CPU Python NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Simulation 7.61 s including imports, 20-query totals per row.

Online MAE .039256 exceeded full .022041 by .017215 [.016991,.017439]. Random minus online .000107 [−.000124,.000339] was inconclusive. Change-only .030886 beat both scheduled estimates. Providing the mean rate reduced online MAE to .012824. Random and online simplex clipping occurred .331% and .336%. All 14-bit count round trips and target checks passed.

The local aggregator receives 64 full edges and emits two seven-bit counts. Scheduled sensing emits 64 bits and uses history. This comparison assumes different sensor access and storage. It refutes any communication advantage inferred solely from per-event widths under local aggregation. No future state enters inference. The known-rate diagnostic uses privileged simulator information. The reversal suggests measuring change on part of the budget to stabilize rate estimation. Test without a privileged rate next.
