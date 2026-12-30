## R125 normalized parameter uncertainty
PASS at 64. Target-aware short likelihoods selected 23 partner bits and 41 equality bits, MSE .02342818, improving over source by .00288364. Half split .02330238 and best single .02338424 both did better. Diagnostic optimum 33 partner bits .02330123. At 256 the selected 208 partner bits lost to source by .00021355.

Self-audit. The score uses no target outcomes. It uses the known size, rate grid and law menu. Equal normalized weighting leaves 96.45% drift uncertainty but only 1.74% law uncertainty at 64. A weak fixed split and the adverse larger-budget comparison prevent a broad benefit claim. R124 parameter replay and independent backward calculations passed. Next carry source outcome contrasts into the short-observation objective.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. normalized.csv search .044 and .096 s, shared target setup .238 s, audit .165 and .354 s. Equal transitions and retained bits within budget. Historical design inspired by R124.
