## R75 matched family sizes
PASS. Mean fixed minus mixed MSE .0000046820. Ratio one tied at zero probes. At the other five ratios the mixed family selected respectively (early,late,lead) = (1,4,1), (2,8,2), (8,24,2), (8,24,3), (8,32,3). Gains ranged from .000001118 to .000009320. All five beat the transferred sparse fixed comparator too.

Self-audit. Both families score 33 candidates per ratio, but the mixed family shares posterior calculations with fixed alternatives and builds on previous failures. Source fixed scoring took 4.665 s and subsequent mixed scoring added .060 s using cached terms; these are not independent speed measurements. The new target L=18 tests size interpolation beyond the source. Exact source risk is privileged. Next test selection using finite source episodes.

R25 environment. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. policies.csv repeats reference time by size and incremental time by size, ratio and family. Both R74 and R73 numerical replays passed. No stochastic seeds.
