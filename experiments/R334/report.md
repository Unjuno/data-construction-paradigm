## R334 — PASS
Cloud CPU, NumPy SciPy scikit-learn 1.8.0. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Original left/right MAE .070801/.067256. Reflected left/right .067711/.071061. Oriented improvements .003545 [.002760,.004329] and .003350 [.002539,.004161] with simultaneous coverage at least 95% under fit-level t assumptions. Every mirrored risk matched its mapped original to 1e-12.

Mean 4505600 source readings per fit. Generation 9.164 s, fitting 16.607 s, calibration and features 5.539 s, prediction .365 s total excluding scoring. Matched panels retain identical 480-bit information up to permutation and use 1920 calibration plus 16 query readings. No sign input for ranking. Reflection reverses location and orientation together. Reflected oracle errors .063560/.063449 barely differ despite clear ranking differences. No universal preference for right follows. Test blind orientation inference from row multiplicities.
