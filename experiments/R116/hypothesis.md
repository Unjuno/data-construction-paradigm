## R116 denser drift law
H. The R114 fixed-layout learned estimator still has lower MSE and higher MAE than parity under an unseen 129-point drift prior with matching mean and variance.
T. Freeze the same 32 R114 fits. L=32, q=.5, equally spaced symmetric k grids with 9,33,129 and 257 points, rescale to variance 20/3. Compute target probability by R72 forward flow for each k, compare nine-point replay to R115 and verify by a separate backward recurrence. Integrate R115 aggregate laws with correct prior weights. Record posterior mean, median and both frozen predictions. No retraining. Primary 129, others descriptive.
D. Joint PASS if 97.5% paired seed intervals for parity minus learned MSE and learned minus parity MAE both strictly positive at 129. FAIL if either strictly negative, otherwise UNCERTAIN.
C. Matching variance changes endpoints slightly and higher moments. Coarse support may affect posterior medians more than means. This tests a prior shift, not new dynamics.
U. Conditional on historical fits. The grids are finite, no continuous-limit claim.
