## Split binary modalities
H. A 48 change plus 16 jump-two bit design improves over pure change by >.001 endpoint MAE under R430 uncertainty.
T. 8192 independent queries [431,batch,component], 32 batches of 256. Uniform state mode, R430 distributions. Randomly permute each row once. Allocate first 4,8,12 or 16 slots per state to change, remaining to jump two. Estimate rate from change sample and jump-two mass from other sample clipped to estimated rate. Pure change uses equal split. Evaluate full and balanced jump-only (first eight jump one, rest jump two) controls. R430 decoding and truth check. Record mixture-mass and rate MAE, clipping. All schedules fixed before outcomes.
D. 95% paired t interval for pure change minus 48/16 endpoint MAE above .001 PASS, below FAIL else UNCERTAIN. Other splits exploratory.
C. Two disjoint subsamples may be noisy and correlated through drift. A learned decoder could use prior information on both parameters.
U. Unknown rates within specified ranges. One binary decision per event except full. Fixed clock and transition family.
