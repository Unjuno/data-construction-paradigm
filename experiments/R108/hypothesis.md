## R108 learn a scale without outcome supervision
H. Estimating a by aligning source displacement dispersion improves L=28 MSE over R107 hit-only search.
T. Paired fresh 32 seeds 10800–10831. Same samples, grid and model as R107. For each fit regress log within-size standard deviation of signed mean displacement on log L, negate slope to obtain continuous a. Use only 4,6,8 for initial fit, choose b by hit Brier on 10 and 12, reestimate a using all five sizes for final fit. Controls R107 grid, fixed a=1 with searched b, hand a=b=1, shuffled size assignment for estimating a only. Freeze before audit. Verify known-population dispersion and replay grid decisions on a separate R107 seed.
D. Grid minus learned paired seed 95% t lower above .0003 PASS, upper below FAIL else UNCERTAIN. Other comparisons descriptive.
C. Dispersion alignment assumes a stable drift distribution and sampling effort proportional to L². Human choice of the statistic matters. Different observation budgets can break it.
U. Same law and target as exploratory work. Independent draws only. Report feature fitting, search and inference costs separately.
