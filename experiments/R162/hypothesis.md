## R162 Learn a schedule from short hits
H. Selecting the lowest validation Brier score among the seven R161 designs using short hits beats fixed 16 adjacent by >.005 L32 MSE.
T. Known .9 persistence regime, hidden drift, permutation and law. Seeds 16200–16231. Per L=8,10,12 train 4096 and validate 2048 independent worlds with Bernoulli hit labels. Use all 96 transitions per design as R161 (independent short probes, separate hit path). Ridge on sorted triple frequency histograms with intercept, 1/L, orientation/L and their feature interactions. Evaluate all frozen fits on 4096 new worlds L32 per seed using R158 table. Include uniform random design expected loss and fixed 4 spaced. Log search time and choices.
D. Paired seed 95% t lower fixed minus selected above .005 PASS, upper below FAIL else UNCERTAIN.
C. Short hit rankings may not transfer. Sorting drops order and validation adds cost. Regime exposed in training differs from R158.
U. Fixed candidate set, fresh data. No zero-shot persistence claim. Selection consumes seven training and validation observation budgets.
