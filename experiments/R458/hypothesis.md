## Adapting shrinkage from binary event counts
H. Estimating concentration from cycling bits reduces sparse endpoint TV versus fixed .25 shrinkage by >.05 while keeping the diffuse penalty below .003.
T. R457 cycling, 4096 pairs per law family prefixes 45801 diffuse, 45802 sparse. For event counts c_j of 40, estimate concentration S=sum c_j(c_j−1)/(40*39). Compare R457 weight .25, zero and adaptive w=.25*clip(((2/17)−1/16)/max(S−1/16,1e−9),0,1). Source prior mean 2/17. Score endpoint and active TV, weight and S bias. No sparse calibration. No oracle features.
D. Bonferroni paired 97.5% t intervals for fixed minus adaptive sparse above .05 and adaptive minus fixed diffuse below .003 PASS, opposite established for either FAIL else UNCERTAIN.
C. Reusing counts can introduce selection bias. Source concentration known. High sparsity differs from arbitrary shifts.
U. Same 640 bits, local count access, known clock. Only this heuristic tested.
