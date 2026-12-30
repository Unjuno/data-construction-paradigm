## R396 — PASS (exploratory)
Cloud CPU NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Reproduced all 256 × 5 paired regrets exactly, and checked expanded sample variance on every 32nd seed. Fixed vs adaptive population-weighted action MSE .004929 vs .001021. Gain .003908 [.003891,.003924]. At quarter bias MSE .004597 vs .001635 but regret .010251 vs .014643. At 1/16 even MSE favored fixed. The pooled result is heavily influenced by high bias.
No new samples. Scores evaluated on all layouts whereas utility concerns the chosen winner. This establishes a ranking disagreement, not its sole cause. Train selection on held-out scan success next, charging source simulation.
