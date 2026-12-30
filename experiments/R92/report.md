## R92 correlated reset failure
FAIL. At rho=.25 the frozen gap was 7.5562 millionths. The high-error law contributed 7.5421 including its half prior weight. Supplying rho lowered regret to 1.5254 millionths, still above threshold. At .5 the frozen decoder was worse than no calibration (25.8634 vs 24.4913). At one it incurred twice the uncalibrated gap.

Self-audit. A common flip makes the sign unanimous conditional on any informative blocks. Sign symmetry permits folding positive counts about h/2. Multinomial grouping over five episodes gave 118755 histograms. Both conditional masses, R91 independent replay and no-information limit passed. No target labels or true mechanism flags supplied to frozen decoding. The marginal error is unchanged. The assumed independence turns common-mode errors into false evidence. Both decoder and finite calibration budget matter.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. shift.csv cumulative .573 s on cached R91 weights. Same 320 transitions, 35 resets. Next compare more independent episodes at fixed total blocks and transitions.
