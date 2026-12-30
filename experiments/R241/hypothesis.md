## Fixed sensor calibration
H. At 16 worlds, fixing the calibration sensor to the query sensor loses >.01 mean accuracy versus R240 diverse calibration.
T. Fresh seeds 24100–24163. Repeat R240 at sizes 1,4,16,64. For each of 32 test maps share calibration latent indices across installed sensors, 512 batches each. Pair with diverse calibration and exact map-specific query scores. Verify mixture mean against pooled query. No target fitting.
D. Paired seed 95% t CI diverse minus fixed averaged over shifts at 16 wholly above .01 PASS, below FAIL else UNCERTAIN.
C. A sensor can bias calibration even at infinite batch size, yet its best threshold may also differ. Measure regime errors separately.
U. Known action, balanced laws, no sensor shift within fixed batches. Extra simulation costs for nested comparisons.
