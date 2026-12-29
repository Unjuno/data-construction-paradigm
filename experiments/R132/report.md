## R132 the change relation retains total variation
PASS. Maximum absolute TV discrepancy 1.11e−16 across 72 conditions. At L=32 and rho=.6 the 16-probe MSE was .011512, down .010709. Uniform mask mean .017671, all equal .019096, first equality alone .022221. L=8 population covariance selected ID 6, the complement of agreement, with variance .009384. The polarity is immaterial.

Proof. For category probabilities a and counts i,j,k, global minus local probability equals rho(1−rho)a[i] times ([i=j]−a[j]) times ([j=k]−a[k]). Its sign is positive exactly when equality flags agree for interior rates and positive nondegenerate probabilities. Pooling by sign keeps the full single-probe total variation. This does not preserve all likelihood ratios or prove repeated-probe sufficiency.

Self-audit. Search assumed equality indicators as primitive operations. The source score is the covariance of repeated conditionally independent views computed in the population. No target criterion used to choose the mask. R131 replay and mass checks passed. Next remove the equality primitives and test a generic categorical projection.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. relation.csv source .006 s and audit .075 s plus cached R131 outcomes. 96 transitions and 16 retained bits per deployment. IDs are binary masks in flag order 00,01,10,11.
