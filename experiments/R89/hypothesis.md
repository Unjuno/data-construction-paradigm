## R89 retaining more independent comparisons
H. Four eight-pair blocks at the R88 read budget bring mean regret below 1e−6 after 16 episodes.
T. Preserve one orientation and drift per episode. Reset flips across four blocks. Compare disjoint block pairs (1,2) and (3,4), retaining only disagreements and eligibility. Given drift the two eligibility flags are independent. Convolve the per-episode eligible comparison count distribution over episodes then integrate binomial disagreement errors and posterior rate variance. Verify two-block replay, small enumeration, and mass. Compare 2,4,8,16,32 blocks at 16 episodes. Log resets and read counts.
D. Four blocks below 1e−6 PASS, above FAIL, UNCERTAIN within 1e−10 or replay/mass discrepancy above 1e−9. Other blocks exploratory.
C. Extra resets may dominate cost. Short blocks often lack informative reports. Disjoint comparisons discard information.
U. Known two-rate law and controllable resets only. No transferable optimum assumed.
