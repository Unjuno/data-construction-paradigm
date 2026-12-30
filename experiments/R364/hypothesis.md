## Is exact mask correspondence necessary?
H. A model trained with independently redrawn weighted masks per source cell stays within .002 MAE of training on the exact deployment mask and beats fine training by >.005.
T. Replay R363 weighted deployment for eight fits. Reproduce exact matched risks. Compare fixed independent mask B and per-cell random weighted masks C, using separate streams [364,seed,0/1], against stored fine and matched mask A. Keep identical full labels, 10 sites per panel and source rates. Report A/B overlap and MAE by gap. No mask metadata for classifier.
D. Paired Bonferroni 97.5% t intervals for matched minus C and fine minus C above −.002 and .005 PASS, either upper below threshold FAIL else UNCERTAIN.
C. Exposure to many masks may regularize or dilute schedule-specific structure. B and A have identical sampling distributions but share the source rate estimate.
U. Reused deployment, same weighted mask family, no claim of unseen mechanism generalization. Sensor costs as R363.
