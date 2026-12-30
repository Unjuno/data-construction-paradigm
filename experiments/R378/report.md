## R378 — PASS
Cloud CPU Python NumPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Direct enumeration of 16 detection patterns for each translation and layout plus restricted-growth enumeration of 877 partitions reproduced R377 exactly. Weights 1 and 3 give 36864 observations with multiplicities. Loss numerators were doubled to use denominator 77309411328.

Unique best five-symbol code 3.12.16.32.64 has Brier 9173/77280 and zero regret. Unique best six-symbol code 1.6.8.16.32.64 has Brier 4043/34440 and threshold-two regret 29491200/77309411328. Both class error rates are 1/6. Mask 6 combines groups at zero-based positions one and two, which share no optimal threshold-two layout. Refinement 1.2.12.16.32.64 has Brier 323/2730 and zero regret. The old distinctions can be preserved, but the secondary objective chooses otherwise.
Exact laws and partitions are supplied. Next test whether finite sampling hides the reversal.
