## R381 — PASS
Cloud CPU Python NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
512 independent nested sample paths. Mean withheld regret at 128 and 8192 examples was .00041444/.00010580 for five, .00019920/.00028685 for free six, .00019975/.00007674 for nested six. Absolute free-six increase .00008764 [.00005863,.00011666]. Late improvement from refinement .00021011 [.00019124,.00022898]. Both simultaneous criteria passed. Early nested was slightly worse than free six. Empirical Brier sacrifice .00000461/.00009620. In-sample scores at different sample sizes need not estimate generalization quality.

Refinement never hurt relative to the selected five-symbol parent under exact readout. This follows from being able to ignore extra distinctions. Counts simulate 512 × 8192 labels with shared prefixes. Exact class likelihood groups, feasibility constraints and optimal readout are privileged. Replace the last assumption next.
