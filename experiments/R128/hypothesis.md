## R128 realized short hits
H. At 2048 simulated paths per short state, affine prediction reduces mean total MSE vs the paired frozen short estimator by .001 on new sizes.
T. Seeds 12800–12831. Simulate actual paired walks L=4,6,8 at each of 36 indexed states per size (k, law, order), independent paths. Use nested first 128 and 2048 trajectories per state. R127 predictors with empirical hit rates, L=44,48 at 64 probes. Cache observation-only posterior second moments for action ranking and readout bias. Lock all actions before generating long references. Check sampling against R117, direct R127 risk decomposition and probability mass. Record trajectory count and setup, fitting and audit costs.
D. Paired seed 95% t lower for frozen minus affine (2048, averaged over sizes) >.001 PASS, upper below FAIL, else UNCERTAIN. Smaller training set descriptive.
C. Indexed short simulator states remain available. Finite sampling may amplify bias or variance. Comparison is against paired frozen, not an exact algorithm.
U. Training randomness only. Known two-law observation likelihood and supplied orientation. Shared training labels and nested sizes.
