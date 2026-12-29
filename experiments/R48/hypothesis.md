## R48 allocation limits
H. At unit midpoint price, allowing optimal phase allocation in both designs restores a joint advantage.
T. R47 world and 1024 units. Grid original budget j=0..1024 integer, shifted 1024−j. Endpoint-only costs 2 and 3, joint costs 3 and 4. Floor window counts as before. Compare R46 clipped phase endpoints to pooled single/double counters with identical four-bit storage. Record normalized terminal MSE, law bits, zero probability, phase allocation and compute time. Optimize over all 1025 allocations for each. Include equal-split replay and allocation maximizing information about law only. Report all tied maxima/minima within 1e-12.
D. Endpoint minimum minus joint minimum > .001 PASS, below FAIL, UNCERTAIN within 1e-10 or residual/replay error >1e-9.
C. Target-aware selection is optimistic but gives a bound for this family. Law MI alone may select poorly. An unshifted-only policy tolerates alignment ambiguity to buy extra trials.
U. Known likelihoods. No mixtures of sensor types. This compares integer allocations only.
