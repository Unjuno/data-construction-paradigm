## R144 transfer across a one-step phase shift
PASS. With the unseen start, excluded minus local MSE .001580 [.000813,.002347]. Aligned .001646 [.000949,.002343]. Local shifted minus aligned .000029 [−.000388,.000446]. The last interval does not establish equivalence. Local MAE .124850 shifted and .124887 aligned. Relative advantage survived but individual changes could cancel.

Self-audit. Full heads frozen before paired evaluation. Phase and k never enter predictions. Enumeration, sampled frequencies and R143 feature replay passed. The shift changes the raw law, with exploratory total variation about .110 for local and .080 for global histories. No new dynamics tested. Next integrate over counts to remove test sampling and separate decoder changes from information changes.

R25 CPU. python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. phases.csv R143 training replay protocol on new draws 8.813 s (including discarded marginal heads), shared test .829 s, prediction .296 s. Each arm uses 128 generated transitions, 96 measured steps, 32 retained bits, supplied orientation and size. Aligned and shifted views share paths.
