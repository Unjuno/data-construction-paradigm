## R70 complete fixed-depth grid
PASS. Best static unknown-mechanism depth 28 gave .00452365193, exceeding the R69 risk by .00000185976. Revealing the mechanism to the decoder with a single common depth gave depth 29, .00452252199. The latter is not a policy that chooses its depth conditional on mechanism. All R68 reference rows replayed. Total integration time 21.69 s excluding imports.

Self-audit. No threshold reselected. The gate has higher expected physical costs (16339.26 vs 16328 transitions) at the same 8192 reads. This only excludes fixed depths through 32 under the specified mixture. It does not demonstrate a learned policy. Next choose gates from shorter processes and inspect transfer without using long labels.
R25 environment. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. static.csv records numerical integration timings and losses. No seeds.
