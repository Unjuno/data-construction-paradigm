## R124 allocation cannot rescue the locked pair
PASS for the ceiling hypothesis. At 64 the best split gave 39 equality and 25 partner probes, risk .02362187. Improvement over the best single was only .00007534. Source selection used six equality and 58 partner probes, risk .02775310 and regret .00413123. At 256 the diagnostic optimum used 32 equality and 224 partner probes, risk .01984228, worse than the best single by .00021513. Source regret there was .00011005.

Self-audit. Checked both endpoints and central split. At 64 the source-selected allocation left law-indicator MSE .10940 vs .00517 at the target optimum. This motivates selecting by residual uncertainty about both parameters. The target optimum uses long labels, serving only as a bound. No claim about all mask pairs or nonlinear acquisition.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. frontier.csv two source grids .178 s, target .178 s, plus cached R117 references. 4 transitions per bit.
