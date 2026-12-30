## R160 Raw observation bound
H. With known persistence .9 but hidden drift, law and permutation, even the population posterior mean has pooled MSE >.02 at 16 views.
T. 32 new seeds 16000–16031, 2048 worlds each, uniform drift, law, permutation and orientation. Enumerate 9 x 2 x 6 hypotheses using R131 triple probabilities and R158 targets. Nested 1,4,16,64 views. Report posterior variance, realized probability MSE, law accuracy, and zero-view conditional prior variance. Check posterior calibration by comparing realized and predicted risk. 
D. Paired across view counts, seed 95% t interval on mean posterior variance at 16. Lower above .02 PASS, upper below FAIL else UNCERTAIN.
C. Floor may be small relative to R158 pooled mixture risk. Observer knows dynamics, prior and persistence, but has only the scrambled raw views and orientation for each world.
U. Monte Carlo outer expectation, exact finite posterior up to floating point. Gives a lower bound for compressed predictors on the same inputs, no computational advantage claim.
