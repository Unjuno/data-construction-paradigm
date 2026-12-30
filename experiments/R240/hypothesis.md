## Blind strength regime calibration
H. A batch of 16 unlabeled worlds sharing strength enables >.03 mean gain over mixture without strength metadata.
T. R239 fresh menus 24000–24063. Pair specification still known. One random unseen map and uniform independent latent state per calibration world. Use mean exchanged frequency above midpoint of source .3 and .9 means to choose .3 cut, otherwise .9 cut. No interpolation or target strength input. For each shift average 512 independent batches at sizes 1,4,16,64 using nested prefixes, 32 views per world. Integrate independent query over target maps and states. Report regime errors and query accuracy.
D. Primary 16 minus mixture averaged over shifts per seed. Paired t 95% CI wholly above .03 PASS, below FAIL else UNCERTAIN.
C. Batch composition and map heterogeneity bias regime inference. Also compare one world and 64.
U. Assumes shared strength and uniform calibration population. Batch costs 32 times size extra views per regime. Same sensor pool can recur across worlds.
