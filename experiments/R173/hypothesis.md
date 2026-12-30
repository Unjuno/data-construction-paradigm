## R173 Endpoint range check
H. Rejecting excess between-group variance reduces law-grouped MSE by >.015 vs R172 adaptive while adding <.0005 MSE under persistence grouping.
T. Repeat R172 with fresh seeds 17300–17331. Reject if between-group variance of equality means minus mean within-group variance /64 exceeds (hi-lo)^2/4 for L12 endpoint mean estimates. On rejection set fraction zero. Log rejection rate, pooled and adaptive controls, midpoint.
D. Paired 97.5% t intervals. PASS if law gain lower >.015 and persistence cost upper <.0005. FAIL if gain upper below or cost lower above respective threshold, otherwise UNCERTAIN.
C. Variance for a mean bounded by two endpoints cannot exceed squared range /4, but estimated endpoints, scale shift and finite groups introduce error. Passing is not proof of attribution.
U. Response to a discovered failure on independent draws, same extreme groupings. No safety guarantee.
