## R104 retuning explains the gain
PASS. The grid selected zero threshold, always four. Worst target gap 2.157969 millionths vs 2.164824 original frozen zero and 2.164372 no bit. Gain 6.856e−9 vs original, zero vs retuned zero. At .5 mismatch gap 2.170832 millionths exceeds no bit.

Each fixed rule has affine risk on the mismatch interval. The selected rule reaches its worst at .25 and attains the minimum endpoint Bayes risk among grid channels including abstention. Every rule's worst risk is at least its .25 risk. This certifies the numerical grid solution for this class. Source and target differ only by positive scaling.

Self-audit. No advantage from learning a threshold or switching. The reduction relative to no bit requires 4096 extra transitions and 448 resets versus 320 main transitions. All these decisions assume a supplied target decoder. The larger unresolved DCP question is what can transfer without the long-horizon decoder. Return to the underlying first-passage process with a learned readout.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. robust.csv 11.579 s including conditional integrations, reusing R101 channel construction. R103 and no-bit replay passed.
