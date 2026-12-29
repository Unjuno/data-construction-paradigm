## R28 scale-dependent reversal
PASS. At 1048576 steps the square-root risk .00105499 beat proportional .00108931 and fixed .00421807. Margin .00003432. Proportional was better at 256 through 65536, then worse at 262144 and 1048576. At 64 windows coincide. The tested grid does not locate a unique crossover. Maximum normalization residual 1.91e-10, maximum absolute difference from the event mixture 6.64e-11.

### Limit calculation
Write p=k/(8n), m=64n/b. For IID flips the block event probability is [1−(1−2p)^b]/2. If b=o(n), this is asymptotic to bp, so the independent binomial count converges to Poisson(8k). An offset repeated pair gives probability 2p(1−p), with limiting mean 2k for b=8 and zero for diverging b. Aligned repeated pairs always cancel. If b=n/8, m=512 and the IID probability tends to [1−exp(−k/32)]/2 while either repeated phase vanishes. The target tends to [1−exp(−k/4)]/2 or zero.

With event update matrix A, a Poisson count of mean u yields exp(u(A−I)) by summing powers. Averaging counter likelihoods over the uniform hypotheses and applying the posterior mean gives limiting risks .00421806 fixed, .00100986 sublinear diverging, .00108842 proportional. The risk is continuous even at zero-mass codes since the loss is bounded. This limit is shared by all diverging sublinear windows here. It does not single out square-root growth.

Self-audit. These are known-law numerical risks for a fixed four-bit device, not a learned extrapolator. Longer intervals reject offset events, yet IID cancellations remove information. Determine their separate finite-n contributions next. No speedup claim.

R25 environment, no seeds. OPENBLAS_NUM_THREADS=1 python -W error run.py fresh.csv then python analyze.py fresh.csv. growth.csv includes an independent sum over 0–256 events using binomial or Poisson weights. Missing tail mass is included in normalization checks.
