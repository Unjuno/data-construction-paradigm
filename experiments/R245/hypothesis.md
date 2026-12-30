## Learning a calibration rule
H. A learned total-to-cut lookup gains >.01 over the direct mean under shifted calibration prevalence.
T. Fresh seeds 24500–24563. First 32 R244 maps at L12 strengths .3/.6/.9 with uniform calibration priors 0/.5/1. For each total choose the smallest cut maximizing expected balanced query accuracy weighted by source total mass. Compare training on .5 only and untrained direct. Evaluate disjoint next 32 maps at L32 .35/.85 priors .1/.5/.9, exact R244 integration. Use direct fallback for aggregate mass <1e-12. No target labels for selection.
D. Seed paired 95% t CI on varied minus direct averaged over .1/.9 and both strengths wholly above .01 PASS, below FAIL else UNCERTAIN.
C. Extra training populations may trade balanced accuracy for robustness. Report balanced separately and construction time.
U. Known action and exact source distributions. Fixed budget of 512 calibration views.
