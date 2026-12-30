## One reference — FAIL
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Generation 4.34 s including discarded training hits for RNG replay. Reading all three channels jointly .149 s excluding aggregation. Per target 96 transitions and eight triple reads vs four alone. Spacing one duplicates the reference.

All four rules mapped 1,3,5 to 1,5,5 in all 32 trials. Spacing-three success 0/32 [0,.109] per rule. Paired gain zero with empirical [0,0]. Source means .73451,.66926,.64230 vs test .72701,.62526,.59123.
Self-audit. Verified direct codes against R179 histograms on first seed. Concatenating a constant reference coordinate cannot affect Euclidean ranking. Subtracting one baseline leaves a nonlinear spacing shift. No label leakage or prediction claim. Try bracketing with disjoint reference intervals, compare paired and independent acquisition.
