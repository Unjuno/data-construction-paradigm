## R205 Machine-constructed four-category codes
H. A four-symbol code selected by two-view population TV beats a random code by >.05 accuracy at 256 observations for both strengths.
T. Seeds 20500–20531. Train on R202 exact signed two-view difference at rho=.60, L12 drift scaling, latent prior unchanged. Start from a random surjection of 27 symbols onto four, greedily move single symbols to maximize compressed TV for at most 20 steepest steps, stop at no strict gain. Do not use equality features or deployment outcomes. Compare initialization, a random search with exactly the same candidate count, R204 bits, raw. Evaluate new L32 1024 worlds per seed and strength .45/.75 with 256 views. Record maps, costs, source TV and posterior and realized accuracy.
D. Paired seed 97.5% t lower greedy minus initialization above .05 at both strengths PASS, upper below for either FAIL else UNCERTAIN.
C. Maximizing discrimination at two views may collapse distinctions needed at 256. Population law and known likelihoods are strong supervision. 
U. No finite-label discovery claim. Equal candidate counts do not imply equal runtimes. No test-selected maps.
