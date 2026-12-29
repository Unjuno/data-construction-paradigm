## R88 paired resets
H. Sixteen same-orientation calibration episodes with two independent sensor resets each reduce R87 mean regret below 1e−6 without labels.
T. Split 32 short pairs per episode equally between two blocks. Each block uses fresh pairs from the same drift and orientation. Independent flips with the same hidden rate. Observe disagreement only if both blocks are informative. Compare shared flip across blocks, independent orientations, trusted R87 and independent resets. Exact sums for 1,4,16,64 episodes. Verify disagreement probabilities by enumeration and calibrator mass. Same 64 transitions and read limits per episode, extra reset cost recorded separately.
D. Mean gap at 16 below 1e−6 PASS, above FAIL, UNCERTAIN within 1e−10 or checks fail at 1e−9.
C. Disagreement identifies e only up to reflection e vs 1−e. The rate prior excludes this ambiguity. Resetting hardware while preserving the world may be impossible.
U. Known two-point prior and independent reset law. Reuse R87 fixed deployment policies and weights.
