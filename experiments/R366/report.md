## R366 — FAIL
Cloud CPU NumPy SciPy scikit-learn, three workers. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Window MAE .082001, randomized .080959. Randomized minus window −.001042 [−.002272,.000189], below the .002 criterion but sign uncertain. Adjacent sampled pairs 144 vs 36.375, positives 6.719 vs 6.635, panels with at least two hits 2.013 vs 1.208. More multi-hit rows did not deliver the hypothesized benefit.

All window risks reproduced and row and site sampling totals verified. Summed worker seconds .25 trades, 19.81 generation and checks, 11.93 training, 29.02 common, 186.13 search excluding target simulation and scoring. Same physical costs as R365 per arm. The forest's input histogram and sorted row counts omit specific same-row site associations even though the query reward uses such associations. Test exact information loss separately from learning in a finite world.
