## Identical observations from disjoint clocks — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Total 3.00 s. Schedule TV 1, maximum ordered observation TV 4.95e−17 or less, maximum absolute risk difference 1.39e−17 or less. R200 positive control TV up to .106785. Endpoint risks omitted by design.

### Proof
Let P have every row equal to stationary count distribution a and D=I−P. Since P and D are complementary projections, the local transition after g pairs is P+rho^g D. Conditional on initial count i the probability of j then k is
(Pij+rho^g Dij)(Pjk+rho^h Djk).
Averaging over schedules therefore uses only 1, E rho^g, E rho^h, E rho^(g+h). Both uniform schedules have gap multisets {1,2,3} in each position and span multiset {3,4,5}. Multiplying by a_i proves equality for every ordered triple. The global law is a mixture of constant and iid samples independent of gaps. Schedule supports are disjoint. Independent scheduling across blocks gives equal conditional product measures. Matching latent priors, orientation, and independent passage outcomes then gives identical joint input and label laws, preserved by a common permutation or compression.
 
Self-audit. No timing data exposed. Conditional equality precedes fitting. Simulations checked by direct transition powers. This provides a concrete identification limit, not a limit for all dynamics. Reusing a gap pair across blocks violates the product assumption. Test ordered, sorted and unknown permutation readouts next.
