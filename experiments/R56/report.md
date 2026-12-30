## R56 estimated-noise decoding
PASS. Across 32 independent seeds and the equally weighted grid, lead two minus selected risk averaged 9.4217e-7 [7.9673e-7,1.0876e-6]. With privileged decoding on the same choices the gain was 5.3548e-7. At e=.4 the estimated comparison favored selection by 2.1067e-6 while the privileged contrast was −1.3201e-6. A larger relative lead does not mean lower absolute risk. At chance the selected policy incurred 6.2974e-6 excess over its calibrated oracle.

For signed lead k, plug in the estimated report error in the order log odds. If a,b are likelihoods of a directional history under the two orders, the report-dependent squared loss factor becomes [a(1−q)^2+bq²]/2 for plug-in posterior q. History probabilities still use true errors. Direct small-path checks including contradictory reports at estimated zero and exact-noise equivalence passed.

Self-audit. The short and long models share physics and a uniform prior. The decoder no longer receives true noise but calibration assumes independent duplicate errors. Each method shares 512 calibration reads per realization outside deployment. Selection and calibration .359 s across 224 rows, excluding table construction and long audit. No runtime advantage claimed. Next test common errors invisible to repeated readings.

R25 CPU environment. python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. mismatch.csv records paired estimates and oracle risks.
