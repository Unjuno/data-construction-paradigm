## R108 dispersion-aligned transfer
PASS. Grid minus learned .001746 [.000668,.002824]. Learned MSE .004893 vs fixed a with searched b .004895, hand .004863 and shuffled-size .013558. Estimated exponent mean .999654, SD .011159. The fixed-a contrast interval includes zero, not evidence of equivalence. Hand remains slightly better descriptively.

Self-audit. The size-normalization statistic is designed, and only a is label-free. b still uses short outcomes. The machinery learns a scale within one prespecified power family. For N independent steps and conditional mean m, variance of the signed mean equals Var(m)+E[1−m²]/N. Both terms nearly follow inverse squared size here. Binomial integration and R107 grid replay passed. Next remove this budget scaling.

R25 CPU. python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. dispersion.csv shared source 1.171 s, scale fitting .027 s, learned search .829 s vs grid 3.327 s, learned refit .207 s, shared test .034 s, learned prediction .050 s, audit .221 s. Same R105 reset costs at R107 sizes.
