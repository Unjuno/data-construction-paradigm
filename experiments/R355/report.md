## R355 — UNCERTAIN
Cloud CPU NumPy SciPy scikit-learn, three workers. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Fine .064086, duplicate .089974, fixed unit .068233, staggered unit .067763. Staggering gain .000471 [−.000436,.001378], covering both zero and .001. Recovery contrast .009268 [.008345,.010191]. Gap 8 worsened .057066 to .058576. An edge-spanning bin was positive at least once in 33.18% of cases. Staggering changes measured information. The same-bit-budget fixed unit arm already recovered much of the loss.

Worker seconds source 6.62, training 9.62, common 19.15 and joint 119.55 excluding expansion, target generation and checks. Same 3932160 source readings per fit, 1920 per calibration and 16 per clean query. Frozen model, predefined schedule. Next test whether source-only validation can choose mass without target tuning.
