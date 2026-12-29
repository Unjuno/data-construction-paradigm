## R91 transfer a low-reset design
H. A calibration design selected at L=8 by an integrated source regret constraint meets 1e−6 mean regret at L=24.
T. L=8 R84 source policies. Six ratios. Source deployment weights computed at L=8. Calibration always L=8 with 32 pairs per episode. Search blocks 2,4,8,16,32 and episodes 1 through 16 using R90 full counts. Select minimum extra resets (b−1)n satisfying mean gap below 1e−6 then fewest transitions then smaller b. Use conservative lattice upper with step .001. Lock before L=24 target integration. Record whole search and post-lock oracle comparison at target. Compare R88 two-block replay and one-report equality.
D. Selected target upper below 1e−6 PASS, lower above FAIL, otherwise UNCERTAIN including empty feasible set or failed checks.
C. Contrast between orientations depends on size. A fixed absolute tolerance may permit cheaper target designs. Resets are prioritized, not assigned a monetary cost.
U. Same known rate prior and analytic likelihoods. Lattice bounds exclude floating point. This is constrained model-based choice, not learned dynamics.
