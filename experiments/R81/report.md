## R81 reversed rankings confirmed
Joint PASS. Removing order at width one changed label MSE by −0.00069774 [−0.00080512,−0.00059036] and transferred policy MSE by +0.00005237 [0.00004678,0.00005796]. Paired 97.5% intervals. Target effect by increasing budget ratio in millionths −32.54, +3.13, +38.48, +68.47, +108.79, +127.88. Ratio one is a descriptive counterexample to universal harm.

Deleting vs retaining order yielded 84.90% vs 7.81% no-probe policies, 2591.23 vs 2568.75 expected target transitions, .121% vs .268% missing labels requiring fallback. Fewer probes permit more reset pairs at fixed read budget.

Self-audit. Reused R80 after parameterizing seed start and output only. Independent simulator draws with a common target law. No target access during selection. The result rejects using smaller label MSE alone as a reliable transfer criterion here. It does not identify the mechanism. Table size, fallback and loss of orientation all change. Next permute orientation within count and fold, preserving empirical occupancy.

R25 CPU. python ../R80/check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. reversal.csv retains all R80 controls. Shared generation 7.249 s, search .804 s, scoring .665 s, cached target audit 2.805 s excluding reference setup.
