## R395 — FAIL
Cloud CPU NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Mean regret raw .018446, fixed .011116, full with raw tie resolution .011978, adaptive .012402. Gains .006044 [.005665,.006423] and −.001287 [−.001644,−.000930]. Mean per-symbol residual weights rose from .098 at uniform to .919 at half point mass. Largest descriptive shortfall vs fixed occurred at quarter bias (.014643 vs .010251).

For integer residuals d scaled by 16, s is squared norm of their sum and q the sum of squared norms. The retained fraction is clipped n(s−q)/((n−1)s). Using all scans per symbol estimates variance and actions on the same data. No law metadata enters selection. 256 source policies, 8192 labels each, five sets of 512 scans and four evaluations per set. Full uses raw tie resolution unlike early uniform-tie baselines. Measure score error separately from action regret.
