## Finite mixture — UNCERTAIN
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Sampling 2.31 s, fits 9.05 / 9.14 s, prediction on 6545 histograms 6.16 s, audit 3.17 s. First attempt failed before scoring due to classifier vs histogram axis order. Header preserved. Transposed decisions and checked against source mixture ceiling and R228 decisions.

|Strength|Single|Diverse|Shuffled single / diverse|Diverse minus single 95% interval|
|---|---|---|---|---|
|.35|.508965|.506308|.499903 / .499507|−.003055 to −.002258|
|.60|.525314|.516857|.499391 / .498962|−.009275 to −.007639|
|.85|.503551|.504450|.498776 / .499285|−.000230 to .002028|

Primary gain .000899. Upper bound barely exceeds .002. Self-audit. Frozen informed search, matched finite labels, no supplied strength feature. Exact test integration uses decisions fixed before evaluating the target law. In contrast with R228, .35 changes direction. Estimate how much of the difference persists under the same finite feature family with population training.
