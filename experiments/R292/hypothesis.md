## Continuous clock parameters
H. At 65536 transitions, a two-clock log-frequency slope fit has L32 MAE below .05 under continuous hidden parameters.
T. 64 seeds 30100–30163, 1024 worlds each, independent a,d uniform [-1,1], same scaling form as R291. Paired 4+7 and 4+9 splits and single 7 assuming a=0. Estimate log2 amplitude at each clock via Jeffreys-smoothed change frequency (X+.5)/(n+1), extrapolate a line to 32. Compare unrestricted estimates and projection clipping a,d individually to training ranges. Check noise-free inversion. No candidate-specific endpoint values in estimator. Integrate L32 equality by supplied reset formula. Report simulation and inference costs.
D. Seed t 95% interval on clipped 4+7 MAE wholly below .05 PASS, above FAIL else UNCERTAIN.
C. Slope estimation amplifies noise over time. Projection supplies parameter bounds. Clock 9 lengthens baseline but reduces counts.
U. Correct functional family. No simulator labels or target observations for fitting.
