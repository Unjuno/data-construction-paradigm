## R194 Population role effect
H. In the population ridge limit the original model beats swap averaging at spacing five but loses at one.
T. Enumerate R193 training distribution with fixed normalized ridge .01/24576. For each latent drift, law, strength, orientation, scale and spacing compute sorted-triple probabilities by R131. Disjoint blocks independent conditional on latent state. Use exact conditional first and second moments to form 63-dimensional normal equations. Enumerate all 10^4 observed category tuples per latent state to score clipped L32 losses. Compare original, swap-averaged and retrained pooled duplicate. Validate moments against enumeration and passage targets against R158. Report energy and cross terms.
D. Deterministic PASS if clipped original minus averaged >1e-6 at 1 and <−1e-6 at 5. FAIL if either reversed by >1e-6, else UNCERTAIN.
C. Horizon shift, persistence shift and regularization could keep symmetry useful even without finite sample noise.
U. Known simulator for expectation only. Population fit represents an idealized limit, not a finite-data success or computational speedup.
