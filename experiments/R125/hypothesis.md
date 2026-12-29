## R125 allocation without long outcome tables
H. At a different size L=24, a design minimizing the sum of normalized posterior drift and law variances reduces MSE by .001 vs source allocation at 64.
T. R124 IDs and splits. Compute design scores from four-step likelihoods at L=24 using known grid and priors only. Divide each expected posterior variance by its prior variance. First minimum within 1e−12. Lock before generating any L=24 passage values. Compare R124 source, half split, drift-only, law-only, diagnostic optimum and best single, plus 256 exploratory. Verify R124 parameter scores by independent evaluation at L=32 after locking. Check new first-passage values by independent backward recursion.
D. Source minus normalized >.001 PASS, below FAIL, within 1e−10 or failed checks UNCERTAIN.
C. Equal weighting encodes a choice. Different target functionals may require different weights. Given size and priors is model-based adaptation, not zero-shot inference of an unknown law.
U. Finite prior, exposure and mechanism set. Known hit tables for target decoder only.
