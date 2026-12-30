## Source-only classifier — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. R212 discovery 7.80 s including controls. Separate classifier sampling 1.19 s, fitting 17.84 s across three codes and both label columns. Test generation .55 s, predictions 3.86 s, informed audit 1.21 s. Classifier adds 8192 labeled worlds of 64 views per seed. Random-phase cosine features normalized by sqrt(2/256), common directions across arms, no intercept.

|Scale / strength / views|Automatic|Naive|Human bits|Automatic shuffled|Automatic informed realized|
|---|---|---|---|---|---|
|12 / .60 / 64|.57095|.53436|.62253|.50815|.57266|
|32 / .45 / 256|.59256|.53928|.59213|.50354|.63809|
|32 / .75 / 256|.56958|.53775|.58109|.49646|.66748|

Primary 97.5% intervals [.57479,.61033] and [.55240,.58676]. Reversal recovered 30/32. Self-audit. Classifier fit on separate source streams. No strength, scale, latent labels or target likelihood supplied at prediction. Known candidate family and class labels at source remain necessary. Informed gap larger at .75. Three simultaneous shifts preclude attribution, so cross them separately.
