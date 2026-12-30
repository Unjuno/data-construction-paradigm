## R25 indistinguishable resets
PASS. At n=1024 four-bit MSE fell from .02726848 to .00101101 (difference .02625747). Raw .02696460 vs .00038868. Given the law, four-bit errors .00099586 vs .00099636, so nearly all improvement comes from resolving the law. Maximum column residual 9.08e-13.

For fixed k, each independent one-step reset is Bernoulli(p) under both laws. Any encoding of these draws leaves the conditional law prior unchanged. The aligned even-horizon targets are t=(1−(1−2p)^n)/2 and zero, since every repeated pair cancels. Even given k the optimal prediction is t/2 and MSE t²/4. Averaging gives the .02677055 floor. Two-step endpoint success probabilities are 2p(1−p) and zero.

Self-audit. Known exact likelihoods and a designed pair boundary supply the decoder with strong structure. The two sensors match primitive transitions, not reset costs. No learned generalization claim. Next remove exact sensor alignment while keeping the target fixed.

Cloud CPU Python 3.12.14 NumPy 2.3.5 SciPy 1.17.0. No random seeds. Run python check.py, OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. risks.csv records numerical sums. Independent integer recurrence, enumeration through even n=16 and R22 counter checks passed.
