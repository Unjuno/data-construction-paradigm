## Four reads — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup 23.17 s for both training counts and all three source spacings. Audit 7.59 s, references 1.15 s. Common generated transitions and labels. Per-deployment learned and four-view fixed each consume 96 transitions and four triple reads. Fixed can train one design alone.

|Policy or train / test views at fixed five|Spacing 1|3|5|Pooled|
|---|---|---|---|---|
|Learned|.035611|.033914|.032094|.033873|
|2 / 2|.035501|.032239|.031494|.033078|
|2 / 4|.034089|.030724|.029969|.031594|
|4 / 2|.037897|.034002|.033202|.035034|
|4 / 4|.034639|.030272|.029456|.031456|

Learned minus 4/4 .002417 [.001966,.002867]. Two more unknown readings without refitting reduce MSE .001484 [.001302,.001667]. Further pooled gain from refitting .000138 [−.000188,.000464]. Informed 4 .032137, uniform 4 .034166.
Self-audit. Histograms checked against component means. Same paths, orientation, sample count and ridge capacity. Reference observations supplied routing only. Losing to a fixed head may reflect discarded reference content, not inherent inferiority of mixed sensing. Test direct integration.
