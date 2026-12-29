## R36 finite source pairs
PASS. At 4096 pairs the shared minus independent mean deployment risk was .00396 [.00368,.00424], means .017411 and .013449. Exact best binary code agreement 0/32 vs 17/32. At 256 pairs independent selection won on average by .00208 [.00128,.00288], with 5/32 oracle matches. Search across both sizes and conditions .741 s; shared synthetic draws .074 s excluding mask creation and evaluation.

Self-audit. Only pair codes enter training. First codes and uniforms matched, generation via exact counter likelihoods. A subset of masks was checked against direct sample encoding, with separate margins for empirical views. The finite-sample result concerns code selection only, as the decoder still knows the distribution. Dropping shared phase may sacrifice useful information for other target modalities. Next test frozen codes against phase-dependent and phase-independent targets.

R25 CPU environment, python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. sampled.csv contains winners, with generation shared per seed. Oracle comparisons use the pre-existing R34 result after selection.
