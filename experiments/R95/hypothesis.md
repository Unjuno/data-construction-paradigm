## R95 raw-path confirmation
H. Supplied-law posterior MSE favors eight blocks under R92 mixture but four under R94 beta.
T. 32 independent seeds 9500–9531. Per seed 4096 calibration histories per arm with 2048 per rate. Independently generate raw drift, orientation, four reset pair counts per block and flips. Use same rate balance across four arms. Compute supplied posterior using direct sign likelihood products given informative count, independently of folded FFT tables. Evaluate rate MSE and scale by locked R91 target weight. Replay against R93–94. No target samples select anything.
D. Joint PASS if 97.5% two-sided paired t intervals for four minus eight exclude zero positively for mixture and negatively for beta. FAIL if either strictly opposite else UNCERTAIN. Report discrepancies vs integrated gaps separately.
C. Finite sampling of rare misleading histories may mask the reversal. This confirms simulator and integration, not external validity.
U. Seed variability only. Common known priors and unchanged deployment weights. Four independent simulation streams within seed.
