## Independent learned transfer with nuisance coordinates
H. Centering beats raw orientation routing by >.0005 endpoint MAE and reduces prediction flips under coordinate relabeling by >.05.
T. 12 independent R336 deployments and R328 rankers seeds 338000–338011, orientation seeds 338100–338111. Reproduce R337 fine training. Apply offsets −6 and +6 columns by circular roll only to orientation inputs after duplicate expansion. Original unshifted choices determine primary MAE. Average disagreement with unshifted over both shifts per fit. Include designed rule, balanced and centered gains and count cases crossing the boundary.
D. Two paired fit 97.5% t intervals (Bonferroni) for raw minus centered MAE and flip rate. Both lower bounds exceed respective thresholds PASS, either upper below FAIL, else UNCERTAIN.
C. Median roll can wrap rare noise bits and confound invariance. Report flips conditional on no boundary crossing. Stabilizing orientation need not improve ranking.
U. Coordinate origin changes only at classifier interface. This does not test physical shift of the whole sensor. Same R336 and R337 budgets, no target fitting.
