## Automatic four-symbol search — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Greedy and random each scored 37985 candidates total across 32 seeds, including their shared initialization. Greedy .229 s, random .281 s, total setup .532 s. Encoding and likelihood audit 1.96 s excluding test draws.

|Map|Source TV|Posterior accuracy .45 / .75|Realized .45 / .75|
|---|---|---|---|
|Initial|.000457|.5542 / .5738|.5553 / .5742|
|Greedy|.003132|.6645 / .6897|.6624 / .6934|
|Random search|.001902|.6273 / .6532|.6290 / .6509|
|Equality|.003356|.6940 / .7206|.6937 / .7224|
|Raw|.003458|.6981 / .7217|.6992 / .7238|

Greedy gains over start .1103 [.0959,.1248] and .1159 [.0940,.1378]. Gains over random search .0373 and .0365. Deficits to equality .0295 and .0309.
Self-audit. Candidate construction uses only the source two-view signed probability difference. Same map deployed unchanged across strengths. No prescribed equality transform in search. Population access and known deployment likelihood are strong advantages, not evidence of sample efficiency. Test empirical estimation under matched budgets.
