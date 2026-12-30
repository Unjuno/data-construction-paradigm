## Does an individual prior ever require three symbols?
H. Some nonempty open subinterval of gap-4 priors requires three symbols even if the encoder can adapt to the prior.
T. Reuse R368 integer rewards. For each threshold and definite class, retain all actions maximizing that class reward. For each retained action solve all linear optimality inequalities at the ambiguous posterior p exactly over [0,1]. Union intervals for that class and intersect over the four thresholds. Check all R370 interior priors. Classify gaps between the two binary cut regions, endpoints and ties.
D. A positive-length uncovered interval inside (0,1) PASS, else FAIL. Exact rational arithmetic. Constant class at p=0 or 1 handled separately.
C. Decision changes may synchronize at one prior or admit overlapping maximizers. A grid in eighths could miss a short interval.
U. Exact diagnostic of these laws only, not an estimate from simulations.
