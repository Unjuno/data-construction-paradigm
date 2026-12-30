## R229 Finite mixture replication
H. At R226 label budget, mixed training improves .85 accuracy of staged sensors by >.002.
T. Same 64 staged maps, new seeds 22900–22963. R226 random Fourier classifier, 4096 labels per class, 32 views, compare .60 only vs R215 balanced .30/.60/.90. Common latent indices, directions, .60 subset. Compute exact realized decision accuracy over all L32 32-view histogram states per R228, strengths .35,.60,.85. Verify source mixture ceiling and population decisions against R228. Evaluate shuffled-label classifiers. Separate sampling, fitting and audit costs.
D. Paired seed 95% t lower mixed minus single at .85 above .002 PASS, upper below FAIL else UNCERTAIN.
C. Finite nonlinear learner may not estimate small contrasts. Exact integration removes evaluation sampling noise but retains fitting variance.
U. Source selection informed, classifier not given likelihood or strength. Fixed menu.
