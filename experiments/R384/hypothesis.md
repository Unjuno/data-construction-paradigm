## Shift averaging under uniform starts
H. At 512 scans, averaging rewards across cyclic shifts reduces nested regret by >.004 and restores a positive nested advantage over free six.
T. 256 fresh R383 paths seeds 384000–384255 and stream [384,seed,1]. Matched scans 512/2048/8192. Sum action success over all 16 translations of each scan without changing the calibration code. Compare with unaugmented scans, and check exact population means preserved. Uniform ties. Cost excludes any extra physical readings.
D. Paired Bonferroni 97.5% t intervals at 512 for raw minus averaged nested and averaged free minus nested. Both lower bounds above .004 and zero PASS, either upper below threshold FAIL else UNCERTAIN.
C. Translation invariance is supplied, not learned. A biased start distribution can invalidate augmentation. Copies are dependent, seeds are inference units.
U. Same selected geometry and objective. Source law and code constraints remain known.
