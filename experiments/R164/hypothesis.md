## R164 Equal-budget selection
H. Conditional selection beats a common schedule chosen by mean validation loss across regimes by >.0005 pooled L32 MSE.
T. R163 unchanged with seeds 16400–16431. Both policies fit seven designs per regime and use identical validation predictions, each keeps regime-specific predictor weights. Common picks one index per seed using mean validation over regimes. Fix ties to earliest. Include fixed 4x5, uniform random expected, widest.
D. Seed paired 95% t lower common minus conditional above .0005 PASS, upper below FAIL else UNCERTAIN.
C. Conditional selection may overfit smaller validation sets. A common design might match it.
U. Matched costs for schedule search only. Regime membership provided for model routing. No held-out law.
