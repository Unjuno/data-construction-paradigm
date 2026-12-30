## Independent confirmation — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup including EM 17.41 s, joint evaluation 10.15 s. Reversal weight check passed.

|Law|Single|Mixture|Equal|Directional difference and 97.5% paired CI|
|---|---|---|---|---|
|Local|.027090|.027920|.035295|harm .000830 [.000663,.000997]|
|Global|.022683|.021129|.018686|benefit .001554 [.001339,.001768]|

Self-audit. Independent seeds for discovery, fitting and evaluation confirm the opposing effects with fixed six predictions. Source law gap .579 measured only after EM. Unknown permutations share a known group and no labels enter alignment. Stronger global gains do not imply uniform robustness. Equal weights still win globally. Reused simulator and fixed repeat probability leave sensitivity to law shift open. Next vary repeat probability without refitting.
