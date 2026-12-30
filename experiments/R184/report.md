## Read budget — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Generation 2.28 s, shared cache and evaluation .66 s. All four blocks generated, 96 transitions. Per-world read counts below exclude counterfactual evaluation of other arms.

|Allocation|Spacing 3 at 16 / 64 / 256|Overall at 256|IID overall at 256|
|---|---|---|---|
|Four, paired|.401 / .512 / .827|.854|.333|
|Four, disjoint|.453 / .520 / .734|.806|.337|
|Three, paired|.457 / .584 / .857|.873|.328|
|Twelve|.576 / .831 / .988|.968|.331|

Primary .82715 [.80321,.85109]. Three paired reads outperform four descriptively. Self-audit. Same worlds, paired channels share positions, disjoint controls share latent states. Arm costs count triple accesses, not simulation speed. No inference about downstream utility. Test if the extra unpaired observation increases contrast variance despite reducing marginal variance.
