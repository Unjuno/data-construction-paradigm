## R38 independent finite calibration
H. Independent pairing helps terminal prediction and harms original-phase prediction by more than .05 normalized MSE each, even with 64 calibration examples.
T. Seeds 3800–3831 fixed, R36 selection on 4096 pairs at e=.1. Generate separate 64 calibration worlds and one sampled observation per world, shared across methods. Supervise with exact simulator target values, including conditional probabilities, not binary outcomes. Read out code means (empty bin global mean). Score locked decoders by integrating over fresh deployment observations. Include training mean and full four-bit calibration, six R37 targets. Use population variance for scoring only.
D. Terminal shared minus independent and original independent minus shared, paired 97.5% two-sided t intervals (Bonferroni). PASS both lower > .05, FAIL either upper < .05, otherwise UNCERTAIN.
C. Supervised labels are privileged, and full code can be under-sampled. Unequal batch sizes favor the original. Calibration data must not affect mask search.
U. Independent seed blocks cover training and calibration, not new laws. No zero-shot claim.
