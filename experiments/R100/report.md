## R100 constructive channel fails to induce switching
FAIL. At 64 independent auxiliary worlds the bit had accuracy .749605, false positive .263613 and true positive .762824 for beta. Both adaptive and best fixed achieved 2.138424 millionths, always using four. At 128 worlds accuracy .829117 and gain .006129 millionths, still below .01. R99's assumed .90 channel overstates this diagnostic's reliability.

Self-audit. Every auxiliary world has its own rate independent of deployment rate conditional on family. Both rates have the same family prior, so the bit is marginally independent of deployment rate. One-world classification identity and R99 replay passed. The family persists and likelihoods are supplied. No labels used. Classifying family accurately may differ from signaling the rare circumstances where action changes.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. bit.csv cumulative .657 s. At 64 worlds, 4096 additional transitions and 448 within-world resets per bit versus 320 main transitions. At 128 both auxiliary costs double. No cost saving established.
