## Three-view counterexample — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Population scoring .78 s excluding analysis. Full relative residual .769234. Contractions and marginalization verified, all pair scores identical after rescaling within 1e-12. Among 130816 unordered map pairs, 12753 have a reversal above tolerance. These comparisons share codes and are not independent.

|Map index|.30 TV|.60 TV|.90 TV|
|---|---|---|---|
|489|.00070223|.00273943|.00035073|
|172|.00060094|.00267041|.00047441|

Codes in ranks.csv are indexed by 9i+3j+k. Witness maximizes the smaller of the two opposite margins. Self-audit. Same arbitrary two-bit maps, same latent prior, one more observation sharing the gap pair. Two-view proportionality does not extend to three. Rankings on exact source statistics do not establish transfer to longer samples or other strengths. Test the frozen witness independently at new scale and strengths.
