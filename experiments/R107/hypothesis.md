## R107 short-only construction search
H. Source validation can select power transforms that improve L=28 probability MSE over a uniform candidate at the same model size.
T. 32 seeds 10700–10731. R105 train counts and sizes. Ridge on powers 0..3 of mean signed step times L^a crossed with 1,1/L,order times L^(−b), twelve columns. Grid a=0,.5,1,1.5 and b=0,.5,1,1.5,2. Fit on sizes 4,6,8 and select by pooled hit Brier on 10,12, breaking ties in grid order. Refit all on the five sizes and audit on common 4096 L=28 worlds only after locking. Uniform baseline averages all 20 deployment losses. Record benefit vs hand a=b=1, b choices conditional on a=1 and the post hoc oracle. Check hand design replay against R106 and R72 reference.
D. Uniform minus selected paired seed 95% t lower >.0005 PASS, upper below FAIL else UNCERTAIN.
C. Search may only distinguish gross scale mismatch. Same information throughout. Source validation noisy and hand candidate informed the grid. No unrestricted discovery.
U. Same dynamics. Selection uses only realized short hits. Search and full-grid audit costs separate.
