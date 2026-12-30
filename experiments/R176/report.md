## Two moments — PASS for ranking only
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Source observations and fitting 4.55 s, data and evaluation 1.46 s. Only L12 calibration required. Test batch uses a dummy target table to preserve sampling without computing hit probabilities.

Mean absolute covariance .00012866 under persistence and .00102415 under .25 corruption. AUC 1.0, empirical paired bootstrap [1,1]. Paired wins 32/32, exact 95% interval [.891,1]. No unseen failure bound from the bootstrap.
Self-audit. The second moment is reconstructed exactly from four existing sorted observations, checked against explicit expansion. Law tags set ordering only. The statistic is human-designed, endpoint relation estimated without hit labels. Only two synthetic alternatives, single group size and no operational cutoff tested. AUC cannot establish risk reduction. Freeze a cutoff before new draws.
