## R106 sample-dependent reversal
Joint PASS. Small full minus blind .00013875 [.00002105,.00025644]. Large blind minus decaying .00015113 [.00013964,.00016262]. Paired 97.5% intervals. Full minus blind reversed at larger sample count to −.00005453. Decay beat blind by .00015866 even at small count. With large count, permuted minus decay .00014936. MSE rows (full, blind, decay, permuted) were .005091,.004952,.004793,.004960 and .004704,.004758,.004607,.004757.

Self-audit. Same samples, nested counts within each size, fixed ridge and evaluation. Removing columns changes effective dimension. Permutation preserves dimension and marginal values within size and removes useful order alignment. This supports an effect of orientation over the lower-dimensional restriction alone. The decay form is a human prior. Next learn the construction from short outcomes. No inference to arbitrary dynamics.

R25 CPU. python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. order.csv source 4.273 s shared, fit 5.598 s, test generation .041 s, prediction .558 s, reference .127 s. R105 per-world transition costs.
