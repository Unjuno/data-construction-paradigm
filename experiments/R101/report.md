## R101 lower classification accuracy, better downstream decision
PASS. Source chose −1.25. Compared with zero threshold, accuracy fell from .74961 to .66315 while target gap fell by 4.420e−9 to 2.134004e−6. Best fixed action with this bit gave 2.146493e−6, worse than the zero-threshold fixed decoder. Switching gained 12.488e−9, offsetting the decoding loss. Four was selected with probability .88812. Relative to no signal, total reduction was 30.367e−9.

Self-audit. The threshold selects when evidence for mixture is strong enough to change allocation. Both decoders know its actual channel. R100 replay and monotonicity passed. Source and target weights rescale the same loss, so the ranking transfers mechanically. This is a designed finite search and a very small absolute change at high auxiliary cost. Next test the frozen choice on independent auxiliary draws.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. quantize.csv search 1.555 s for 25 candidates. Same 4096 auxiliary transitions and 448 resets per bit as R100. No increase in deployment bit width. R100 channel default unchanged.
