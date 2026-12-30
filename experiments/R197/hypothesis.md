## R197 Horizon stability
H. At strength .60 the population sign pattern from R196 persists for L=16,24,48: positive derivative and one interior crossing.
T. R194 frozen weights and R196 quartic diagnostic at scales 16,24,32,48. Hold strength .60, change observation drift scale, orientation feature and target horizon together. Validate L32 against R196 and direct intermediate q values at each L. Record target generation and response evaluation costs separately. Compare integer spacing 5.
D. PASS all minimum derivatives >1e-8, zero-retention penalties below −1e-8 and end penalties above 1e-8. FAIL any reversed beyond tolerance else UNCERTAIN. Stop inference on validation residual >1e-10.
C. Shorter horizons change label probabilities and drift dispersion. Longer horizons concentrate observations despite more expensive targets.
U. Known-world expectation and finite scales, no complexity claim.
