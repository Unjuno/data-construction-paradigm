## Rare refresh and an exponential horizon
H. At size L>=24, even the best estimator from L² consecutive transitions has equal-prior absolute risk >.23 for predicting endpoint equality probability after 2^L steps.
T. Four uniform states. World A never refreshes, B independently refreshes with probability 2^-L per step. Hidden world, known L. Direct simulator consumes L random bits per step to test refresh and two for the replacement. Target is a scalar probability to fixed precision, not an individual realization. Derive exact short TV and two-point risk. Include direct refresh-flag and zero-data controls. Verify by exhaustive paths for n<=6 at L=3,4,8. Compare matrix powering and sequential distribution updates to L=16. Compute stable formula at L=4,8,12,16,24,32,48,64.
D. PASS if lower bound proven for all L>=24 and checks agree, FAIL if contradicted else UNCERTAIN.
C. A known transition kernel permits fast analytic propagation but a rate hidden from observations may be statistically inaccessible. Per-step random bits are not exposed.
U. Information limit under stated observation access. No computational lower bound. Exact enumeration and floating point timings separated.
