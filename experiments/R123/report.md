## R123 complementarity insufficient at equal split
FAIL. Source partner 95 (total ups at least two) produced .02367854 target MSE. Best single .02369721 minus pair was .00001867, below .0003. Duplicate equality .02396429 and uniform partner .02418846. Post hoc best partner 27 gave .02360930. Even this diagnostic pair fails the threshold at equal split. Mask 95 alone gave .03289328.

Self-audit. A weak standalone mask can complement a law-sensitive anchor. The chosen pair lowered drift MSE to 6.4805 but law MSE rose to .009488 vs all equality .000630. Independent probes, joint mass, duplicate equality and R122 single grid replay checked. Target likelihoods and probability tables were supplied only for deployment scoring and decoding. The split was designed. Next determine whether the failure follows from equal allocation rather than the partner choice.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. partners.csv source grid .225 s and deployment audit .217 s plus cached R117 targets. Same 256 transitions and 64 bits in each deployment.
