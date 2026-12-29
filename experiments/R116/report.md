## R116 persistent reversal on denser grids
Joint PASS at 129 points. Parity minus learned MSE .000876 [.000699,.001052]. Learned minus parity MAE .000494 [.000297,.000690]. Paired 97.5% intervals across frozen training draws. At 257 points corresponding differences .000876 and .000493. Posterior mean minus median MAE fell from .002666 at nine points to .001844 at 129.

Self-audit. Source models trained on the original nine-point prior. Only the deployment law changed. Denser support alone does not explain away the ranking under matched second moments. Endpoints and higher moments also changed. Forward mass propagation and backward hit recurrence agreed at 1e−10. Nine-point losses and distances replayed R115. Generalized only its normalization to support arbitrary grid lengths. No continuous-prior claim.

R25 CPU. python ../R115/check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. support.csv replay fits 6.832 s, integration by grid .175, .671, 2.096 and 4.440 s. Next change the temporal law while preserving all isolated reset observations.
