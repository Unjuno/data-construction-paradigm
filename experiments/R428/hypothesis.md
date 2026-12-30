## Independent realized-loss confirmation
H. Online reuse reduces realized MAE at .10 refresh and full-refresh alignment difference lies within ±.01.
T. 8192 fresh trajectories over 20 queries per refresh, independent streams indexed by [428,refresh percent,batch index,component] with 32 batches of 256. Generate mode, schedule, drift, change, type, candidate and tie order separately. Recompute schedule scores by explicit row sums and compare decisions with R427. Record per-trajectory totals. Both policies send 1280 bits. No outcome conditioning for primary loss.
D. Bonferroni 97.5% paired t intervals over trajectories for random minus online realized MAE at .10 above zero and alignment difference at 1 contained in (−.01,.01) PASS. Upper gain below zero or alignment interval wholly outside margin FAIL else UNCERTAIN.
C. A marginal control interval can exclude zero by chance. Inspect independent full-refresh result without pooling. Analytic independence is the basis for a zero prediction.
U. Fixed law, balanced temporal probes, synchronized sensor and decoder, supplied endpoints.
