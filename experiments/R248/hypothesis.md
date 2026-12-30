## Discovering an event for transfer
H. A source-selected count event and frozen decoder improve target accuracy over a frozen total-only decoder by >.002.
T. 32 independent seeds 24800–24831. R245 maps, source L12 .3/.6/.9, target L32 .35/.85, equal mixture of calibration priors .1/.9 on both. Search per-world events count <= t for t in 0,2,4,8,12 using source expected optimal cut accuracy. Pick first maximum. Freeze decoder for each event and pooled comparator before target integration. Use pooled fallback for joint source probability below 1e-12 and direct for unsupported totals. Audit selected, zero and uniformly random candidate. Check both marginals and reproduce R247 zero mass.
D. Paired seed 95% t interval selected minus pooled wholly above .002 PASS, below FAIL else UNCERTAIN.
C. More conditioning can overfit the source sensor distribution. Random baseline shares decoder training but has no search.
U. Human event family, 512 views, population training, known action. Same priors, unseen maps and strengths. Record search cost including verification.
