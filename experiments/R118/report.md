## R118 one temporal bit
PASS. Eight four-step probes lowered ambiguity from .0160840 to .0060556 (62.350% reduction), versus .0057193 using both counts. At one probe the reduction was 14.28%, at 64 it was 99.748%. Not an overall prediction error reduction for hidden drift.

Self-audit. For unequal counts the persistent likelihood is .4 times iid. The three equal-count cases have distinct likelihood ratios except under symmetry. Pooling them into one bit loses information. Enumerated two-probe outcomes and checked normalization and full versus bit risk ordering. Inputs cost 4n transitions, 2n pair endpoints before compression, n starts for linked vs 2n for isolated, n bits retained vs two ternary counts per linked probe. Known drift, orientation, law menu and target tables are supplied. Next search a binary observation using only repeated draws from a shared latent world.

R25 CPU. python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. linked.csv integration .190 s plus cached R117 target values. No sampling intervals.
