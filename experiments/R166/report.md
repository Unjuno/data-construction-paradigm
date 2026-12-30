## Hidden persistence — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Replayed training 29.03 s, L12 calibration .10 s, prediction audit 4.46 s, diagnostic simulation 4.77 s, references 1.15 s. Source calibration adds 8192 six-transition probes per seed. Test prediction costs 96 transitions plus 6n for diagnostics shared per persistent regime.

|n|Routing accuracy|Weight MAE|Estimated nearest|Estimated fixed|Informed nearest|
|---|---|---|---|---|---|
|1|.6302|.4349|.039773|.043370|.023882|
|8|.7857|.2114|.028616|.028399|.023882|
|64|.9870|.0890|.024569|.024221|.023882|
|256|1.0000 rounded|.0474|.023992|.023570|.023882|

At 64 excess .000687 [.000605,.000769]. Midpoint fixed without calibration .027309 beats both estimated variants at eight. Fixed design here uses four views spaced five.
Self-audit. Hidden persistence used for simulation and informed scoring only. Invariant statistic checked for all permutations. Seed-paired comparisons integrate prediction error via an independently checked quadratic identity, possible because diagnostics and prediction worlds are independent. New test streams, same R165 fits. Routing accuracy does not establish a benefit over calibrated fixed observation. Test reuse of target views without auxiliary worlds, accounting for selection dependence.
