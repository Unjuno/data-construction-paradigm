## R221 Frozen witness transfer
H. At L32 strengths .35 and .85, map 489 beats 172 at .35 and loses at .85 for 64 shared views.
T. Fixed R220 witness. Enumerate multinomial count vectors for 3,8,16,32,64 views in four symbols and compute exact mixture TV and equal-prior Bayes accuracy with informed priors. Check normalization, three-view tensor contraction, nondecreasing TV with views. No reselection. 
D. PASS if both directional 64-view accuracy margins exceed .001. FAIL if either below .001 by >1e-8, otherwise UNCERTAIN.
C. Short-view objective may rank long-view performance poorly. This is a known-distribution ceiling, not a classifier trained without target data.
U. Deterministic quadrature up to floating point. No claim beyond the two held-out settings.
