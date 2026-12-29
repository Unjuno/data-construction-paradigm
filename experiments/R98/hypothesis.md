## R98 exhaustive continuation test
H. For every possible four-world R97 prefix, four-block continuation has strictly smaller conditional posterior MSE than eight-block continuation.
T. Enumerate unordered sign count types under each of four states, with multinomial multiplicity over worlds. Include all prefixes and both continuation families. Integrate posterior variance, check state normalization and compare unconditional values against direct enumeration of full four-block histories. Check R97 bank decisions. Report mass of exceptions and maximum expected adaptive gain.
D. Minimum conditional eight minus four rate MSE above 1e−12 PASS, below −1e−12 FAIL, otherwise UNCERTAIN. Failed mass or replay checks above 1e−10 UNCERTAIN.
C. The prior and restricted prefix may force this ranking. Global family knowledge could reverse it.
U. Numerical finite sums at a single budget. No claim of dominance outside reachable posteriors.
