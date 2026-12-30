## Curvature as a counterexample
H. Adding unknown bounded curvature to R293 changes the minimax reading order for .1 expected error to Theta(L^4).
T. At clock k let x=(k−4)/L. Reset probability 2^(-k+3a/16−2bx+c x²), independent a,b,c in [-1,1]. Same access as R294. Lower bound via a=b=0 and c=±1. Upper via clipped log-frequency interpolation from 4,7,10. Audit all clocks at R294 sizes L>=32 with high precision, verify noiseless inversion and binary risk at 64L² vs 64L^4 using binomial CDF through L128.
D. PASS only with matching proof and checks, FAIL on counterexample else UNCERTAIN.
C. Larger clock indices amplify curvature but make events exponentially rare. Constants might render the upper bound impractical.
U. Known quadratic log family. This is a statistical bound and the numerical audit does not simulate the full budgets.
