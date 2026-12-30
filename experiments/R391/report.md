## R391 — PASS (exploratory)
Cloud CPU NumPy SciPy, OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
All R390 endpoints reproduced exactly. At 1/16 bias, raw .021807, half .015490, full .035933. Gains .006317 [.005366,.007268] and .020443 [.019187,.021699]. Three quarters gave .013845. At 1/8 bias three quarters .012640 vs full .072322. At zero, full .000442 vs three quarters .000825.
Matched 256 policies, three laws, 512 scans reused. Five readouts per case without new observations. Mixing is applied before argmax. Discontinuities at full averaging may reflect ties between rotations. Check whether retaining raw coordinates solely to break ties suffices.
