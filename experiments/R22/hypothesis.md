## R22 streaming observation construction
H. Selecting a randomized 16-state counter by source mutual information reduces terminal MSE vs clipping at 15 by more than .001.
T. R21 law and horizons. Counter starts at zero and advances one on each flip with probability r/(1+a*j), j=current state, absorbing at 15. Search r in {1,.75,.5,.375,.25,.125}, a in {0,.05,.1,.2,.4,.8}. Evaluate conditional state distributions by matrix powers. Select maximum I(K;state) at n=16 with uniform latent rate index K, first tie. Freeze for other n. Compare output entropy selection, clipping, constant retention search and offline quantiles. Record all candidates and search cost.
D. Primary clip minus MI-selected risk at n=1024. PASS > .001, FAIL below, UNCERTAIN within 1e-10 or row residual >1e-9. Check constant thinning against binomial.
C. Variable acceptance may add little over constant thinning. Known source prior, fitted decoder per horizon. No terminal probabilities in selection. Same internal counter width excludes randomness hardware and access to events.
U. Numerical finite sums over a limited grammar. No finite-sample estimation error or proof of optimality.
