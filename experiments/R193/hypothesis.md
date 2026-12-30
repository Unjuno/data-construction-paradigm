## R193 Label scaling
H. Fourfold training data reduce role energy by >.0008 compared with the R192 training count.
T. 32 independent seeds 19300–19331, paired test sets as R192. Fit true partition on 1 and 4 independent R188 training datasets per seed (additional seeds 193000+3j through 193002+3j for j=0..31). Accumulate Gram and RHS, scale ridge by number of datasets. Check first fit vs direct solve. Report energy, cross, clipped MSE and ablation gain per clock, estimate training costs.
D. Seed paired 95% t lower mean energy reduction above .0008 PASS, upper below FAIL else UNCERTAIN.
C. Better estimation need not resolve negative transfer. Population role terms can survive. 
U. Nested samples, fixed number of clocks. Training cost grows fourfold in labels. Energy is diagnostic only.
