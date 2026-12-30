## Broken query symmetry
H. At 512 scans and 1/4 extra probability of query start zero, cyclic averaging increases nested regret by >.01 over raw.
T. 256 fresh R384 source fits seeds 385000–385255. Keep calibration and source code construction unchanged. For each bias numerator h in 0,1,2,4,8 over 16 mix uniform query starts with a point mass at zero. Independent streams [385,seed,h]. Matched raw and averaged nested decisions at 512 scans. Recompute true action values and full group oracle per bias. Verify uniform case and show averaged population reward independent of bias.
D. Paired 95% t interval over source and readout paths for averaged minus raw at h=4 above .01 PASS, below FAIL else UNCERTAIN.
C. A fixed coordinate preference may make gap inference less valuable. Removing absolute location can be harmful even with accurate code selection.
U. Query shift only, stationary between fitting and testing of readout. Other biases descriptive. No selection using bias metadata.
