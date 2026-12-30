## R174 Location-sensitive check
H. Lower-tail screening reduces law-grouping MSE by >.015 and costs <.0005 in persistence ordering.
T. R173 with seeds 17400–17431. Reject when more than 10% of 128 groups have equality mean below lo minus twice their sample standard error. On rejection use pooled. Threshold heuristic, no calibrated p-value. Include previous variance check.
D. Use empirical paired seed bootstrap percentile 97.5% intervals (20000 resamples, RNG 174). PASS if law gain lower >.015 and persistence cost upper <.0005, FAIL if opposite bounds miss either, otherwise UNCERTAIN. Constant contrasts produce point empirical intervals only. Also report exact binomial 95% rejection intervals.
C. Local law resembles independent counts under wide spacing. Mixed groups may mask this and high noise may cause false positives.
U. Bootstrap does not measure unseen rare failures, particularly for constant samples. Extreme orderings only.
