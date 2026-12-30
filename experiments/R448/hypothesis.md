## Across-fit replication of choice attribution
H. Graded coverage reduces total MAE versus extremes while reducing useful targeting relative to extremes.
T. 16 independent paired fits of R446, 4096 laws per training arm, 1024 fresh target laws per fit with one 256-case batch per stratum. Use [44801+2*rep,batch,component] training and prefix plus one for target. Same learner seed 445. Compare actual risk A, exact within-stratum reassigned risk P and targeting benefit B=P−A. Verify A_ext−A_grid=(P_ext−P_grid)−(B_ext−B_grid). Record fixed half performance.
D. Bonferroni paired 97.5% t intervals over fits on A_ext−A_grid and B_ext−B_grid above zero PASS, either upper below FAIL else UNCERTAIN. Absolute sign of graded targeting descriptive.
C. Source dependence may swamp case benefits. Case reassignment is a diagnostic only.
U. Fixed nine actions, source and target ranges, known family and clock. No target labels used during learning.
