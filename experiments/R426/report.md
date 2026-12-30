## R426 — PASS
Cloud CPU Python NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Run 3.38 s including imports.

Let U be single uniform risk, O orthogonal risk, D double risk and A initial calibrated risk. After j refresh opportunities the mode distribution is a mixture of original and uniform with original weight (1−r)^j. Every fixed schedule has uniform risk U. Therefore cumulative gain over M queries before charging calibration equals (U−A)[1−(1−r)^M]/r, bounded by (U−O)/r. Matrix iteration agreed within 1e-13. At .10 even the perfect ceiling .00107245 falls short of U−D=.00122741. Critical perfect refresh probability .087375. At .05 and M=20 the learned net gain was .00012741 [.00012214,.00013268] cumulative MAE (95% across calibration seeds).

Both use 64(M+1) transmissions. This finite-law bound assumes a fixed schedule class, fresh random temporal masks and no use of past query bits. It does not bound other sensors or adaptive updates. Next attempt to avoid dedicated calibration using the previous query transmission alone.
