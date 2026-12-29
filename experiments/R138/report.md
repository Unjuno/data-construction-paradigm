## R138 gain decomposed
PASS for small information gain. Duplicate minus joint Bayes risk at 16 views .00027751 [.00019366,.00036136]. Additional joint readout excess .00022843 [.00014990,.00030696]. Net integrated reduction .00004908 [−.00008606,.00018423]. Joint, duplicate and random-partner Bayes risks .019787, .020065 and .019809. At 64 views joint gain .000550 [.000485,.000615] descriptively.

Self-audit. The bit counts are correlated. The recursion uses four joint outcomes per view and checks both marginal binomials. Four-view enumeration, R137 replay and independent squared-loss decomposition passed. The model leaves additional error as well as facing limited incremental signal. This bound concerns totals, so retaining per-view pairings may matter. No claim that access to D universally bounds an empirical MSE change.

R25 CPU. python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. information.csv R137 refits 7.293 s, numerical audit 3.689 s. Blank entries for unaudited fitted heads. R137 acquisition counts at 16 views, four times those at 64. Priors used only after model locking.
