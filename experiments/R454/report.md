## R454 — PASS
Cloud CPU Python NumPy SciPy mpmath. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Simulation 1.63 s including imports.

At size 16 root minus uniform endpoint MAE .002792 [.002303,.003282]. Root .016304, uniform .013512, ridge .027948 and direct .002227. Jump total variation .440132, .355722, .602106 and .053627 respectively. Across sizes 4,8,16 mean nonconstant frequency magnitude fell .3990 to .2976 to .2144. Root endpoint errors decreased (.026115, .021970, .016304) while jump TV increased (.159585, .296972, .440132). Smaller endpoint error therefore did not indicate better law estimation.

Controlled cost 640 active ticks, 256 endpoints versus 640 direct observations or zero for uniform. Dense-power checks passed. Evaluation pairs include identical even observations and no candidate identity. A diffuse prior can make the target close to constant. Next isolate a low-bandwidth direct sensor and test its specificity to the return target.
