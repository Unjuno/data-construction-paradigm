## Acquisition scaling with horizon
H. At L=128 a quadratic budget reduces MAE by >.04 relative to a fixed 65536 observations, and O(L²) readings suffice for bounded fixed-error prediction at arbitrary L.
T. Keep R292 but set d=32b/L with a,b uniform [-1,1], so target log rates remain nondegenerate. Fresh 64 seeds 30200–30263, 1024 worlds each. L=16,32,64,128,256. Equal 4+7 split at 65536 and 64 L² total steps. Clip b and a estimates separately. Reuse exact same samples when budgets coincide. Derive finite concentration bound for desired fixed absolute error and confidence using frequencies and log projection. Verify stable numeric propagation with high precision spot checks.
D. PASS iff paired seed 95% t lower gain at 128 exceeds .04 and bound established. FAIL if upper below .04 or asymptotic counterexample, otherwise UNCERTAIN.
C. Clipping and the size-dependent family may account for stability. Fixed exponent shifts can saturate the target and obscure scaling.
U. Correct scaling form, sizes known. Counting observations separately from numerical arithmetic and clock-control costs.
