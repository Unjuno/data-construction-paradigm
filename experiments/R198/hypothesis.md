## R198 Factorial scale attribution
H. At d=4, rho=.60, changing only the target from L16 to L48 flips the role penalty positive, whereas changing only the observation and supplied metadata jointly leaves it negative.
T. R194 weights, all eight combinations of observation distribution, metadata and target scale 16 or 48. Match drift index, orientation and law. Compute original and averaged risks by R195 moments. Validate diagonal against R197 polynomials at .6^4. Decompose total change by averaging marginal effects over all six orders of factor changes.
D. PASS if target-only penalty >1e-8 and observation-plus-metadata penalty <−1e-8. FAIL if either wrong by >1e-8 else UNCERTAIN. Stop on diagonal error >1e-10.
C. Mismatched metadata may dominate or interact with the target. Off-diagonal cells are artificial interventions.
U. Fixed horizon pair, known generator, no practical extrapolation guarantee.
