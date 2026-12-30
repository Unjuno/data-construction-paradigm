## R215 Source strength diversity
H. Mixing source strengths improves automatic-code accuracy by >.015 averaged over unseen .45 and .75 vs single .60 training.
T. Fresh seeds 21500–21531. Freeze R212 automatic code discovered only at .6. Fit R213 256-dimensional ridge to 8192 independent labeled L12 worlds, 64 views each. Baseline .60, diverse .30/.60/.90 counts 1365/1366/1365 per class. Share state indices, directions, and common .60 subset. No strength input. Evaluate L32 256 views, 1024 paired worlds at .45,.60,.75. Include human bits. Report cost at matched strength and discovery costs.
D. Seed paired t 95% lower diverse minus single mean shifted accuracy above .015 PASS, upper below FAIL else UNCERTAIN.
C. Mixing may cause contradictory decisions, hurt .60 or fail to cover .75. 
U. Frozen sensor, training distribution intervention only. No deployment likelihood. Additional simulation for comparison, same exposure per classifier.
