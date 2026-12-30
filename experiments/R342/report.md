## R342 — UNCERTAIN
Cloud CPU NumPy SciPy scikit-learn, three workers. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
All pooled predictions reproduced. Fine orientation accuracy peak .67312, empty .80192 vs pooled .63872, .82011. Interaction .05258 [.03362,.07153] crosses .05. The cut effect predates pooling. Fine diagnostic MAE .068636 and .068210. Pooled minus fine difference in peak-minus-empty MAE .000221 [.000039,.000403] exploratory. This does not establish that pooling generally helps.

Reused R341 source and target observations, 58.91 summed worker seconds for fits and 15.29 s for prediction including checks. Fine orientation uses twice the transmitted bits while downstream choices remain from pooled data. The observed increase for empty cut may reflect duplicate expansion modifying how counts align. Test equal-bit reconstructions independently.
