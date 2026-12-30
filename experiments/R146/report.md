## R146 reordering is not one intervention
PASS. Independent scrambling raised local MSE .006931 [.006348,.007513] from .022800 to .029731. Of that, .005646 [.005236,.006057] is change in Bayes risk for these fixed two-bit summaries, and .001284 [.000681,.001888] is extra readout loss. This does not establish an information floor for other encodings. Mechanism TV decreased .194921 to .142405 before compression and .154983 to .077059 for the local two bits.

Self-audit. Reversal matched aligned risk to 1e−12 across all heads. The local transition kernel satisfies detailed balance under the binomial marginal. The global mixture is exchangeable. Reversal invariance of the distribution does not imply equal predictions for individual sequences. Uniform per-view scrambling matched independent histogram symmetrization. Next test whether an order-invariant construction recovers some lost information or simply worsens aligned predictions.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. order.csv training 9.193 s, readouts .088 s, audit .899 s. Same 16 views and 96 transitions per input, 32 bits. No target fitting.
