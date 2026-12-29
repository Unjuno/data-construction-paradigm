## R120 recovery fails at 256 worlds
FAIL. Five of 32 selected equality, proportion .15625 with exact 95% interval [.05275,.32788]. Shuffled 0/32. Paired risk .010620, uniform .013856, shuffled .014091. Uniform minus paired .003236 [.002032,.004441] descriptively. Low exact mask recovery coexists with partial risk reduction.

Population scores are reproducible from analyze.py. Equality (238) was uniquely optimal at L=4,8,16,32 with runner-up margins .00630–.00667. Conditional mean variance and the covariance calculation matched. The population objective is aligned here but the finite search is noisy. More mutually comparable observations of the same world might improve estimation without additional transitions.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. small.csv shared generation .0072 s, paired .0030 s, shuffled .0014 s, audit .0146 s. Each seed uses 2048 source transitions with R119 readout assumptions.
