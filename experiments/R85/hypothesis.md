## R85 few-shot confidence calibration
H. 64 labeled short episodes suffice to beat zero probes under shared flips with the R84 policy bank.
T. 64 fresh seeds 8500–8563. At L=8 collect 32 reset pairs and midpoint reports per episode plus a trusted orientation label. Use one shared flip per episode. Estimate pooled majority error on unanimous nonempty report sets by add-one smoothing, freezing the original decoder on disagreement. No supplied flip probability for fitting. Nested 8,64,512 episodes. Freeze each fit before L=22 evaluation on the six R84 policies. Compute quadratic risk curves by interpolation checked against supplied and frozen R84 risks. Record costs and calibration. No deployment labels.
D. Zero minus calibrated risk at 64 averaged across ratios, paired 95% t lower above 1e−6 PASS, upper below FAIL else UNCERTAIN. Other sizes descriptive.
C. Human-designed pooling presumes equal reliability across unanimous counts. It may fail on familiar noise. Labels disclose latent orientation, not future hit probability.
U. Calibration variability only. Adaptation to the test sensor at short length, not zero-shot transfer.
