## R91 constrained calibration search
PASS. The L=8 search selected eight blocks for five episodes, 35 resets and 320 transitions. Source gap .83266 millionths. Target gap .08981 millionths (lattice range .08970–.08992). Post-lock target oracle chose eight blocks for three episodes, 21 resets and 192 transitions, gap .67709 millionths. No candidate intervals straddle the cutoff.

Self-audit. R88 replay within lattice bounds and one-probe equality verified. The L=24 mean squared orientation contrast was only about 11% of source. An absolute error tolerance becomes easier here without better inference about the sensor. The selected scheme transferred feasibility but used 14 extra resets over this finite menu's target minimum. No target selection informed the locked result. Next test calibration when independence of resets fails.

R25 CPU. python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. search.csv records 80 designs. Setup 1.068 s, search 1.278 s, audit 3.843 s reusing posterior integrals. R85 curve parameterized with original default L=22. Reset count is the primary cost only.
