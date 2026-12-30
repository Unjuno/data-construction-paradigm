## Continuous law transfer without supplied endpoints
H. Online scheduling improves long-time MAE over uniform schedules when target jump probabilities are continuous and candidate endpoints unavailable.
T. 8192 new 20-query trajectories, R428 streams [429,10,batch,component], .10 refresh only. Each query p uniform [.2,.8]. Estimate p by clipping .5 + signed transmitted count/(64*.70) to [0,1]. Feed estimated active matrix into R416 batch squaring with stationary rate .70 and level 32. Use true p only for evaluation. Validate against R419 target for first path in each batch and query. Compare single change-only constant p=.5, full detected type fraction (fallback .5), and scheduled random versus online, recording mixture and endpoint MAE.
D. 95% paired t interval across trajectories for random minus online endpoint MAE above .00005 PASS, upper below FAIL otherwise UNCERTAIN.
C. Clipping and nonlinear decoding can shift the ranking. Known average rate, jump family, clock and symmetry still aid estimation. Full destinations cost twice as many bits.
U. Continuous mixtures within supplied family. No candidate labels, no endpoint fitting, no general complexity claim.
