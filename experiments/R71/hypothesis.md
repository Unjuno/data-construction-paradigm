## R71 transferring a gate from short processes
H. A gate chosen solely from L=4 risk improves on the target-aware fixed-depth minimum at L=32.
T. R69 noise model and threshold family 0..9 (stop at 8 probes if absolute lead >= threshold else continue to 32). For L=4 choose smallest risk, lowest threshold wins ties. Freeze and evaluate at L=8,16,32, B=8L². Measure target-aware gate regret, expected transitions and R70 comparator. Save risks for all thresholds as post-selection diagnostics. Verify R69 replay.
D. R70 best static minus transferred gate risk at L=32 >1e-7 PASS, below FAIL, UNCERTAIN within 1e-11 or replay error >1e-9.
C. The same prior and family are supplied at each size. Short risk uses exact synthetic labels and calibrated models. Candidate class excludes other sensing intervals. The hand gate and threshold family were previously studied at L=32; this is an exploratory audit, not independent discovery.
U. No sampled training or noise uncertainty. Record source vs deployment evaluation costs separately.
