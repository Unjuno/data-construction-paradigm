## R176 Two-moment check
H. A source learned relation between equality and its within-world variation distinguishes partial law sorting at .25 from persistence sorting (AUC >.8).
T. Fresh seeds 17600–17631, R175 samples. Two orderings of same worlds, persistence and .25 flipped law. Compute per-world mean equality and unbiased variance across four triples via sorted histogram. From L12 training endpoints fit line through two population sample means (variance vs equality). Score each deployment by absolute covariance across groups of mean equality with mean residual from this line. Compare score distributions via all cross-seed pairs, ties half. Audit actual flip and variance reconstruction.
D. Paired seed percentile bootstrap 20000 draws RNG 176, 95% lower AUC above .8 PASS, upper below FAIL else UNCERTAIN. Report binomial paired ranking too.
C. Correlated sampling noise, scale shift and nonlinear variance curve may confound. Ranking alone gives no deployment threshold.
U. Same four observations, source replay, labels for grouping and evaluation only. Bootstrap cannot resolve unobserved failures.
