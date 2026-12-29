## R47 marginal read price
H. The joint four-bit sensor still beats R46 clipped endpoints at marginal midpoint price one transition equivalent.
T. Same R46 world. Allocate 512 cost units separately to each phase. A window costs 2 or 3 base units plus c for the intermediate sample, with base reset and endpoint read assumed included. For c=0 to 3 in .01 increments take floor(512/(2+c)) and floor(512/(3+c)) windows. Compare fixed endpoint-only m=256,l=170 and four-bit single/double counts. Report all sampled sign changes, zero probability, cost and law information. Replay R46 and check componentwise trial monotonicity. 
D. At c=1 clipped minus joint normalized risk > .001 PASS, below FAIL, UNCERTAIN within 1e-10 or residual or replay error >1e-9.
C. Price ratio is hypothetical. Equal phase budgets need not be optimal. The effect includes fewer observations per world, not only measurement cost.
U. Finite sums. Grid crossings are not universal hardware thresholds.
