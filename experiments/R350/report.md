## R350 — PASS
Cloud CPU NumPy SciPy scikit-learn, three workers. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Fresh joint MAE .063824, disrupted .073086, marginal .072950. Disrupted minus joint .009262 [.008660,.009864]. Mean overlap 6.318 of eight sites. Gaps 4 and 6 again show that marginal can slightly beat joint. Every source column sum remained identical. Common row permutations reproduced all 64 audited schedules.

Summed worker seconds source 10.43, training 9.90, common 5.63, joint 32.43, disrupted 36.70 excluding permutation, audit and scoring. Same 3932160 source readings per fit and 1920 plus 16 per deployment. Only the association across source columns was changed. Per-query counts can change under this intervention, including creation of impossible counts. A fixed-margin swap tests this explanation next.
