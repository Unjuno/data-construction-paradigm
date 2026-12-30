## R126 transferring short scores fails
FAIL. Normalized minus proxy MSE averaged −.00026975. Proxy improved only at L=12, both budgets. Mean regret at 64 and 256 respectively was .000445 and .000531 for proxy, .000228 and .000208 normalized, .003033 and .000073 source, .000230 and .002157 half. The simple source rule was strong at larger budget.

Self-audit. The transferred outcomes are indexed by the same k, orientation and persistence. Even with correct short likelihoods, short hit labels distort action rankings at long horizons. Previous checks for 24 and 32 replayed. Deployment predictions still use known long probabilities. Next remove them by extrapolating a short-size outcome table and measure prediction and allocation costs separately.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. scales.csv all cells, selection .999 s excluding short reference replay and audit 5.873 s. Each reference cost charged to first budget. This size panel is exploratory.
