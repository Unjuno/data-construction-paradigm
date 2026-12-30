## Smaller signatures — UNCERTAIN
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Each class and identity control uses 4096 worlds x 64 views, multinomial generation 2.11 s. Pair and Fourier selection .33 and 3.90 s. Greedy candidate counts 39302 / 29744 / 40124 / 44081 (Fourier / pair / naive / oracle), times .37 / .23 / .28 / .45 s. Unused random comparisons 1.32 s, deployment likelihood 2.48 s.

|Selection|Reversal /32|Identity /32|Posterior .45 / .75|Realized .45 / .75|
|---|---|---|---|---|
|Fourier 16|29|31|.62874 / .65309|.63135 / .65579|
|Pair|22|20|.60932 / .63377|.60989 / .63818|
|Naive|—|—|.60284 / .63002|.60675 / .62500|
|Oracle reversal|—|—|.63688 / .66340|.63968 / .66693|
|Equality|—|—|.69571 / .72133|.69916 / .72070|

Gain vs pair .01937 [.00043,.03831] crosses .015. Self-audit. Verified correct selections reproduce oracle codes. Identity returns the initial map, reducing search cost. Stronger discovery does not remove the need for deployment likelihoods in this benchmark. Next transfer the classifier itself without target probabilities.
