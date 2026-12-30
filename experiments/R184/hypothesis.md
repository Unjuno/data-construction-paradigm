## R184 Four-read allocation
H. A single jointly read triple of channels plus one extra unknown channel achieves >.8 spacing-three accuracy at 256 worlds.
T. New 18400–18431 R183 batches. Generate 4 blocks per world. Compare four reads (unknown at blocks 0 and 1, references both at 0) against disjoint allocation (references 2 and 3), three reads (all at block 0), and R183 twelve. Retain 16,64,256 and iid controls. Preserve 96 generated transitions even with unused blocks.
D. Seed t 95% lower primary accuracy above .8 PASS, upper below FAIL else UNCERTAIN. Constant primary UNCERTAIN.
C. Additional unknown read reduces marginal noise but breaks pairing. Disjoint blocks share law and drift.
U. No training, reference clocks known. Routing accuracy alone ignores fewer unknown views for downstream predictors.
