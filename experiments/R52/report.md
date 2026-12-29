## R52 first-hit stopping
PASS. At L=32 the adaptive cap-eight policy beat the best fixed 0–8 risk by .00000276350. It used 1.993 full pairs on average and 16380.014 expected transitions vs 16370 at fixed seven. The refined fixed optimum was seven throughout, consistent with eight winning on the coarser R51 grid which omitted seven. Absolute gains decreased from .00020096 at L=4 to .000000686 at L=64.

For depth d the hit count weights are those of d−1 unmixed probes and B−2d endpoints, shifted by one up and multiplied by 2p(1−p). Every hit reveals the order. No-hit paths retain equal order probabilities. The posterior conditions on stopping rather than treating the sample size as fixed. Small exhaustive checks and cap-one replay passed; maximum mass residual 1.56e-15.

Self-audit. Saving reads also buys more transitions. This is not a runtime improvement. Perfect orientation labels enable this mechanism. A single wrong report could make early stopping harmful; test read errors next.
R25 environment. python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. policy.csv records all fixed references, no seeds.
