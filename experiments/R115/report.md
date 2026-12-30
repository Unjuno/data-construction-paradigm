## R115 different posterior targets
PASS. At q=.5, posterior median reduced MAE by .002666 but increased MSE by .001524 vs posterior mean. Minimum MSE .0352435 and minimum MAE .1599001 for this aggregate and supplied law. Both tradeoffs also appear at zero and full copying.

R114 model replay integrated over every aggregate. Parity minus learned MSE .000873 [.000720,.001026], MAE −.000536 [−.000704,−.000367]. Absolute distance to posterior mean was .02651 parity vs .01111 learned. Distance to median .02691 vs .02980. These descriptive paired intervals vary training draws only. The discrepancy persists without test sampling. Smaller absolute distance to a median alone need not order expected losses, so both losses were evaluated directly.

Self-audit. Each independent slot pair contributes the mixture of a convolution and a doubled-count polynomial. Removing mixed slots before convolution computes the no-orientation mass. Exhaustive small counts and uncopied binomial replay passed. This posterior is privileged, only used for audit. Upper limits depend on the discrete prior. Next test a denser drift support at fixed second moment.

R25 CPU. python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. posterior.csv repeated R114 training 7.130 s, reference and integration .710 s. Same observation cost. No new deployment draws.
