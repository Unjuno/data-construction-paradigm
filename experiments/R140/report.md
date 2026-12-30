## R140 uncertain conditional construction
UNCERTAIN. Excluded minus local full MSE .000203 [−.000163,.000570]. Average random minus local .000076 [−.000165,.000318]. Full risks local .019705, excluded .019909, duplicate .020251 and random .019782. Additional information from overlap was .00659 bits local vs .00961 random.

Exploratory influence check using saved masks and R133 reference. Seed 14013 was the only T differing from the analytic partition, in six cells. Its local gain over random was .003028. This one seed contributes more than the observed mean gain summed over all 32. All seeds retained. Hypothesis for independent testing is compensation when the first bit is unreliable.

Self-audit. The residual feature covariance matched direct transformed views. The mask construction uses source category frequencies and grouping only. Full risks remain privileged bounds. Random draws estimate a comparator mean, not the best random search. R25 CPU. python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. cells.csv shared setup .298 s, local .013 s, excluded .004 s, audit .880 s. Same R135 source exposure and R139 two-bit deployment.
