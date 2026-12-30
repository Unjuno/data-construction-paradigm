## R45 scarce-event limit
H. Removing event thinning recovers over 90% of the attainable intrinsic improvement at the shortest R44 exposure.
T. R44 law and sensor at d=64: m=256, l=170, cost 1022. Compare shifted 2+2-bit counters with retention .125, .25, .5, .75, 1 and uncompressed independent count pairs conditional on latent phase. Evaluate exact posterior normalized terminal MSE and entropy. Compute raw by full binomial supports. Compare d=1 intrinsic reference from R44. Check d=64 .125 replay, deterministic clipping of raw vs retention 1, and mass residuals.
D. (risk .125 − risk 1)/(risk .125 − raw) > .90 PASS, below FAIL. UNCERTAIN if within 1e-9, denominator below 1e-8, mass or replay discrepancy >1e-9.
C. Even raw events may be too sparse. An uncompressed count oracle only bounds encodings of these endpoint observations, not all sensors. More transitions or other mechanisms may help.
U. One law family. Deterministic sums, no fitted parameters. Separate duration loss from avoidable encoding loss.
