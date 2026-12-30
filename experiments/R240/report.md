## R240 — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Mean query accuracy .66712/.69315/.70542/.70625 at 1/4/16/64 calibration worlds vs mixture .65120. Primary gain .05422 (95% CI .04792 to .06052). Regime error .2370/.0807/.0058/.000015. Training including menus 6.55 s, query integration .52 s, simulated calibration .93 s. Primary costs 512 extra views per shared regime, plus 32 per query.
The decision uses source means and unlabeled counts only. Independent queries share the calibration distribution. Strength is hidden, reversal action supplied. Shared distribution and diversity of sensors may explain success. Batch sampling varies both sensor and latent state. A single installed sensor could break this result.
