## R158 Shift in persistence
H. At repeat probability .3 the global mixture advantage over single persists above .0005.
T. Freeze R157 models. Namespace 158, L32, 8192 worlds per seed and law at .3,.6,.9. Recompute reference hit probabilities at each persistence with R131 recursion and validate .6 against cached references. Keep six inverse predictions and R157 equal control. No shifted examples in training.
D. Paired seed 95% t lower global single minus mixture at .3 above .0005 PASS, upper below FAIL else UNCERTAIN. Other shifts exploratory.
C. Shift changes both hit distribution and ordering evidence. Compare center accuracy separately.
U. Same model seeds, fresh deployment. Parameter shift within known family.
