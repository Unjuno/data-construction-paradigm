## Can class probability fidelity resolve source ties?
H. Minimizing expected squared error of the gap indicator among minimal source codes attains the best held-out value in every R374 fold.
T. Replay 588 folds. For each tied source-optimal code compute exact Bayes Brier risk for the indicator of the first gap as sum of xy/(x+y) over weighted block counts divided by total. Minimize with canonical first tie. Also report maximizer, canonical, and uniform random regret. Compare held-out losses only after choice. Verify source partitions and recorded losses.
D. Any strictly suboptimal choice FAIL, zero misses PASS. Broken checks UNCERTAIN. Distinguish Brier ties and strict counterexamples.
C. A probability-calibrated code may prioritize likely outcomes over action boundaries. A small number of ambiguous folds limits generalization.
U. Exploratory exact table audit. Uses class laws, not withheld utility to select. No model training.
