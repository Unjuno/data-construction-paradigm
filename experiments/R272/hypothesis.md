## Learning the switch from unlabeled correlations
H. With 2048 calibration groups the local rule exceeds the always-endpoint rule by >.0005 mean signed separation.
T. Seeds 28328–28839. Draw R271 profile uniformly per seed, hidden from selection. Nested 128,512,2048 groups, uniform A/B mixture. Estimate normalized agreements c01,c12,c02 on each path. Use parity iff all three positive and 5 c01 c12 > c02, else endpoints. Compare exact profile scores, full oracle, global rules and observation cost (6 states per calibration group, 4–6 per query). Verify population switch for every profile.
D. Paired seed t 95% interval on mean gain at 2048 wholly above .0005 PASS, below FAIL else UNCERTAIN.
C. Ratios unstable at noisy endpoints, switches may be wrong where stakes are low. Known reset and rate moments supply a prior.
U. Single query, calibration shared within profile. No claim of net cost gain.
