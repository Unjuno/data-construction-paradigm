## R29 finite-window decomposition
H. The relative disadvantage of square-root windows at n=1024 is dominated by offset events, while at n=1048576 the IID cost of proportional windows dominates.
T. R28 world, n=4^j j=5..10, b=sqrt(n) or n/8. Evaluate four synthetic combinations. IID event counts from all individual flips vs parity per b-block. Repeated process offset events kept vs suppressed. Other variables fixed. Apply same R26 counter. Split risk changes by averaging both orders of intervention, log interaction and actual-risk replay against R28. Use binomial weights over counts 0..256 and direct event-state recursion. No seeds.
D. For root minus proportional, require offset contribution > absolute IID contribution at 1024 and IID contribution < negative absolute offset contribution at 1048576. PASS both, FAIL otherwise. UNCERTAIN if any margin within 1e-9 or mass, decomposition or replay discrepancy above 1e-8.
C. Interventions require latent law access and are diagnostics only. Interactions make attribution convention-dependent. Report both orders.
U. Known-law numerical risks. Two horizons for decision, no assertion of unique or universal crossover.
