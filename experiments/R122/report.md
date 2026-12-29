## R122 near optimum at one budget, sign blindness at all budgets
PASS at 64. Equality .023964 vs best single .023697 (ID 228), gap .000267. At 1 and 8 probes equality was best. At 256 its gap grew to .004302 (.023929 vs .019627). Equality law-indicator MSE fell to 1.22e−10 at 256 but drift MSE remained 20/3.

Self-audit. With equality, reflecting k maps counts i to 2−i and preserves the observation law. For a symmetric prior the posterior mean of k remains zero even though magnitude may be partially identifiable. Law identification alone therefore need not improve prediction much at large budgets. Posterior hit risks are averaged over supplied orientations. No hit table used to pick the original R120 mask. Full target rankings are diagnostic. Restored drift replay and sampled complement checks passed.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. masks.csv integration .502 s using cached R117 targets. Per arm 4n transitions and n bits. Next allocate distinct bits across probes.
