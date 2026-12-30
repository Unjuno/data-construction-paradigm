## Two equality bits — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup .021 s, count sampling .728 s. Raw / bits / sum / one likelihood totals 2.038 / 1.595 / 1.530 / 1.552 s. Count conversion .0002 / .021 / .036 / .020 s excludes sensor acquisition. Two vs five fixed-length bits per view before count aggregation.

|Strength|Raw / bits posterior at 256|Raw / bits realized|Paired loss and 97.5% interval|
|---|---|---|---|
|.45|.70135 / .69670|.70090 / .69531|.00465 [.00396,.00535]|
|.75|.72523 / .72409|.72580 / .72470|.00114 [.00077,.00151]|

Self-audit. Paired samples and matched known priors. Summing the bits is invariant to reversal, and retaining one bit sees the same multiset of first gaps. Verified conditional vectors match after schedule relabeling, so both controls yield posterior .5 for any view count. The two-bit representation preserves order but is human designed. Small accuracy losses are not equivalence of information. Next remove the prescribed map.
