## Short-hit schedule selection — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Ridge penalty .01 on all coefficients, clipped probabilities. Search 12.82 s across 32 seeds, test audit 1.71 s, reference .50 s. Seven designs each consume 18432 short probes of 96 transitions per seed with shared innovations and shared hit labels. Validation uses separate worlds. Test comparison evaluates all seven after selection.

|Views / spacing|Selected|L32 MSE|
|---|---|---|
|16 / 1|0|.045552|
|8 / 1|0|.050138|
|8 / 2|0|.040825|
|4 / 1|0|.053539|
|4 / 5|2|.033064|
|2 / 1|0|.055316|
|2 / 11|30|.028785|

Selected MSE .029238. Gains over adjacent 16 .016314 [.015566,.017062], uniform .014651, fixed four spaced .003827. 
Self-audit. Training sees independent short hit outcomes only. Drift, law, orientation and permutation shared across candidate comparisons, only orientation and scale supplied with sorted histograms. Neither persistence shift nor novel sensor families tested. Selection transfers across horizons but trails the retrospectively best fixed schedule. The candidate menu and invariance were human designed. Test whether the selection expense buys anything across regimes.
