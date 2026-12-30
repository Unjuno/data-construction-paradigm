## Hidden clock — PASS for mean gain
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Training 16.51 s, reference 1.44 s, evaluation 4.73 s including .044 s for signature comparison excluding feature computation. Three source designs sharing short trajectories. All candidate outputs audited, no outcome-based routing.

|True spacing|Head 1|Head 3|Head 5|Choices 1 / 3 / 5|
|---|---|---|---|---|
|1|.033716|.041659|.045321|32 / 0 / 0|
|3|.033813|.028354|.029309|0 / 0 / 32|
|5|.034273|.025842|.025088|0 / 0 / 32|

Routed .029371. Fixed-five minus routed .003868 [.003474,.004263]. Uniform minus routed .003671. Informed minus routed −.000318 [−.000563,−.000074].
Self-audit. The router receives only unlabelled deployment moments, checked invariant across orderings. The full sample and constant clock assumption matter. Gains entirely from recognizing spacing one. Systematic spacing-three confusion undermines mechanism identification despite lower pooled error. Cross persistence distribution and scale in a population diagnostic.
