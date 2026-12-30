## R31 counter-output ablations
H. At b=2 adding the joint presence bit to the sum recovers over 90% of the risk lost by summing two shifted counts.
T. R30 shifted joint likelihoods for all 16 (n,b) pairs. Map identical states (x,y) to sum, sorted pair, both-positive flag, sum plus both-positive, or full pair. Compute known-model Bayes MSE, law-known risk, occupied outputs, entropy and mutual information with the law. Verify law information and risk monotonicity.
D. At n=1024,b=2 PASS if (sum risk − augmented risk)/(sum risk − full risk) > .90, FAIL below. UNCERTAIN within 1e-9 of threshold, denominator <1e-8 or residual >1e-9.
C. Unequal batch sizes make order rate-informative. A gain may come from distinguishing saturation levels. This tests coding of an already observed pair, not reduced internal storage.
U. Finite sums and fixed prior. Mutually exclusive both-positive under the repeated law depends on perfect cancellation.
