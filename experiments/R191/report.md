## Channel identity — FAIL
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup 24.50 s, scoring 7.81 s, reference 1.18 s. All 63 input coordinates, four reads and 96 transitions. The last two controls duplicate pooled histogram terms, which reduces rank and effective regularization.

|Partition|1|3|5|Mean MSE|
|---|---|---|---|---|
|True|.036887|.033397|.032575|.034286|
|Random|.034047|.032716|.032557|.033107|
|Duplicate pooled|.032637|.031286|.031094|.031672|
|Four unknown|.034472|.030129|.029248|.031283|

Random minus true −.001179 [−.001647,−.000711]. Duplicate minus true −.002614 [−.003036,−.002192].
Self-audit. True and random preserve identical aggregate histograms, checked for every row, with independent train and test partition randomization. Roles are known without using clock or labels. True partition exposes role-specific shifts, random partition also changes the feature distribution. Extra rank could explain pooled advantage. Test frozen swap averaging to avoid retraining differences.
