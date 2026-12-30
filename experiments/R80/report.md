## R80 choosing the observation partition
PASS exploratory. Uniform minus selected target MSE 27.372e−6 [24.505,30.239]e−6. R79 partition minus selected −0.608e−6 [−1.849,0.633]e−6 and binary minus selected 1.771e−6 [−0.680,4.222]e−6. Width one with order won 188/192 times. The machine mostly recovered the original design. No evidence here of beating that design.

At width one, deleting orientation decreased label MSE from .117103 to .116360 yet increased target risk from .0107093 to .0107621. A constant label can also suppress variance while distorting policy rankings. Next confirm both signs and examine probe allocation.

Self-audit. Partition checks exhaust all 195 codes including unused ones. Only source cross-fit hit loss selects the partition. The same data tune the policy, creating possible source overfit. Binary is excluded from partition selection as it would predict itself. The search space, hit definition and decoder are supplied. The result depends on a uniform baseline that frequently drops relevant information.

R25 CPU environment. python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. partitions.csv width zero is binary. R79 read budgets. Shared generation and predictions 7.181 s, eight-way search .806 s, policy scoring across nine arms .580 s, cached target audit 2.872 s excluding reference setup.
