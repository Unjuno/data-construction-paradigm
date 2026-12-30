## Unseen temporal mechanism
H. The frozen R248 pooled rule retains >.70 balanced local versus global accuracy under novel periodic local refresh.
T. Seeds 24900–24963. Same training and evaluation as R248 pooled. Replace only local target trajectories with independently redrawn constant blocks, uniform random phase and per-trajectory length drawn from adjacent integers around 1/(1−rho) with weights matching adjacent copy probability rho. Check adjacent joint law, normalization, reversal and at least one longer-lag difference. Compare original law, direct mean, and no-calibration source-optimal constant cut. Include adjacent-only negative control using triple of observations at times 0,1,1 where local and global coincide.
D. Paired across strengths and priors per menu, 95% t interval periodic accuracy wholly above .70 PASS, below FAIL else UNCERTAIN. Stop if negative control deviates from chance by >1e-9.
C. Sharper persistence decay may simplify discrimination. Compare accuracy shifts separately.
U. Only the local mechanism changes. Known action, hidden law, 512 calibration views and 32 query views, population training.
