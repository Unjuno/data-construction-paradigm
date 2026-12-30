## Calibration reuse — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup 5.65 s and simulation plus evaluation 7.78 s excluding table setup.

|Law|Center|Same block|Other block|Raw|Same minus other paired 95% CI|
|---|---|---|---|---|---|
|Local|.84966|.025152|.029222|.040094|−.004527 to −.003613|
|Global|.33212|.026957|.020747|.020725|.005601 to .006818|

Self-audit. Each decision occurs once per arm, so reusing observations changes risk even at identical alignment accuracy. Global other minus raw .000023 [−.000030,.000075] agrees with conditional exchangeability, without establishing empirical equivalence. Local benefit contradicts universal harm. Separate RNG namespaces and independent blocks given latent state, no target feedback. The design isolates dependence under a fixed law, does not establish learned causal knowledge or transfer to unseen dynamics. Try marginal prediction to avoid hard selection.
