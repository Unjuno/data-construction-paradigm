## R196 Continuous observation memory
H. For each R195 strength, the population role penalty is increasing in effective local retention q throughout [0,rho], and low strengths .30,.45 remain positive at q=0.
T. Frozen R194 weights, L32, same law mixture. Replace retention only for the two unknown local triples by q. Other observations and target probabilities unchanged. Each local triple has quadratic probabilities in q, two independent triples give degree at most four even for clipped losses. Reconstruct quartic from five equispaced nodes on [0,rho]. Check R195 at q=rho^d within 1e-10 and independent interior nodes. Evaluate derivative minima at boundaries and real stationary points and count crossings.
D. PASS all derivative minima and two low-strength intercepts >1e-8, FAIL any below −1e-8 else UNCERTAIN. Stop inference on validation mismatch.
C. Penalizing low memory can saturate or reverse. Continuous q is a synthetic intervention and not necessarily an integer read spacing.
U. Numerical extrema, no formal interval proof or generalization outside this frozen model.
