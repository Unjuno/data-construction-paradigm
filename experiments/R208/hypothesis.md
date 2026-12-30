## R208 Independent repeat confirmation
H. At equal 262144 triples per class, 64-view greedy search beats two-view search by >.02 average accuracy.
T. 96 fresh seeds 20800–20895. R207 design at 2 and 64 only. Draw two-view class pair counts directly from joint multinomial as R206, then symmetrize. Verify expected pair laws against R205. Same initialization, independently simulated source conditions, common 256-view deployments. Report greedy, equal-count random, initial, search and simulation costs.
D. Paired seed 95% t lower 64 minus 2 averaged over both strengths >.02 PASS, upper below FAIL else UNCERTAIN.
C. Repeated views optimize denoising of class pair probabilities but may amplify class-irrelevant latent fluctuations. Greedy candidate counts vary with early stopping.
U. New simulations, known deployment likelihood. Generation timings incomparable across sampling implementations.
