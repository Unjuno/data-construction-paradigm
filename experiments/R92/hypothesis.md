## R92 unreliable resets
H. The R91 selected design still meets 1e−6 target gap when a quarter of calibration episodes share a single flip across all blocks.
T. Keep eight blocks and five independent L=8 calibration episodes. Each episode independently uses a common flip with probability rho or independent block flips otherwise. Freeze the R90 likelihood assuming rho=0. Conditional on rate compute true count probabilities and integrate posterior mean squared error by exact finite convolution over count types. Compare supplied rho and no calibration. Use cached L=24 R91 weights. Test rho=.25 primarily and 0,.1,.5,1 descriptively. Check mass, rho=0 replay and rho=1 unidentifiability.
D. Frozen mean gap at .25 below 1e−6 PASS, above FAIL, within 1e−10 or failed checks UNCERTAIN.
C. A unanimous episode may falsely suggest a low error rate. Supplying rho may restore performance. Calibration changes alone, deployment is still one common flip per episode.
U. Distribution shift is specified by hand. Numerical sums and known priors, no claim for arbitrary failures.
