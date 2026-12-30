## R181 Attribution of spacing-three confusion
H. Shifting persistence alone changes the population nearest signature from 3 to 5, whereas changing scale alone preserves 3.
T. Enumerate R180 population moments for L12 and L32 crossed with uniform persistence pairs (.3,.9) and (.45,.75), uniform drift and law. Local effective repeat rho^d, global rho. Use source L12 (.3,.9) prototypes and mean within-world unbiased variance conditional on latent variables. Evaluate spacings 1,3,5. Validate against independent 65536-world Monte Carlo per cell using direct trajectories. 
D. Deterministic PASS if both primary predictions and joint shift to 5 hold with Euclidean runner-up gaps >1e-6. FAIL if any opposite with gap >1e-6, else UNCERTAIN. Flag simulation disagreement above six standard errors per coordinate.
C. Sampling error, averaging nonlinear response over strengths, or drift concentration may cause mismatch.
U. Population diagnostic using true generator. No new prediction policy. No claim about arbitrary persistence distributions.
