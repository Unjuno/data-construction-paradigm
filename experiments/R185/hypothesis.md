## R185 Marginal versus contrast noise
H. Averaging an extra unpaired spacing-three observation lowers marginal variance but raises variance of its contrast with spacing four and reduces identification accuracy vs three paired reads.
T. New 18500–18531, R184 non-iid setting. Compute sample variances within each strength then average. Decompose changes in Var(X−B) as change in Var(X) minus twice change in Cov(X,B), with B the same spacing-four reference. Compare 3 vs 4 paired at 256 across 32 batches per seed. Include spacing-two contrast and 6 reads paired across two blocks.
D. Three paired seed 98.33% two-sided t intervals on marginal reduction, contrast increase and accuracy reduction. PASS all lower >0, FAIL any upper <0 else UNCERTAIN.
C. Errors involve both contrasts and their dependence. Unequal noise does not force accuracy differences.
U. Independent fits unnecessary, no learned components. Tests equal-weight aggregation, not optimal use of extra data.
