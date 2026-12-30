## Controlled driving variables
H. For R296, a simulator allowing stratified driving variables permits L-independent group count and O(L) random bits per group for fixed .1 expected endpoint accuracy.
T. At k=L choose a uniform discrete driving input from [0,4/H), H=2^L, grid spacing 1/(2H), independently for each transition. Compare state changes with uniform replacement values to passive state changes and passive flags at 64 steps. Verify transition probabilities by enumerating all grid inputs at L=4,8,12 and the short stratum for even sizes 32,64,128,256. Use binomial tails and a worst-case bound. Explicitly account for conditioning and representation costs. Audit via 128 seeds of 512 simulated 64-step batches per law at L32.
D. PASS if analytical worst-case error <.1 and simulation within .01 of population classification error, FAIL if contrary else UNCERTAIN.
C. This is additional access to the simulator, not passive postprocessing. A deterministic probe could be even stronger.
U. Only the R296 pair. The driving variable distribution changes, while the target remains the original process. No access to its hidden threshold or direct labels.
