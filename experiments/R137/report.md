## R137 returning the excluded bit
FAIL. Time duplicate minus joint MSE .00002851 [−.00012224,.00017926]. Upper below .0005. MSE joint .020734, time .020763, drift .030559, shuffled .020892, random .020694, no bits .030721. Joint MAE .117340 vs time .117570. No evidence of equivalence. Random minus joint interval includes zero.

Self-audit. No drift or mechanism indicator in the design. Role names T and D describe the intended signals, not verified sufficiency. R135 replay, swapping feature order and shuffle marginal checks passed. Same underlying 16 triples and 32 slots. Duplication reduces effective model rank. The second direction varies with source size but may barely predict at L=32. Next integrate conditional risks directly.

R25 CPU. python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. joint.csv all 32 seeds combined discovery .365 s, shared source 4.965 s, fit 2.768 s, target generation and scoring labels .425 s, prediction .138 s. R136 training exposure, deployment 96 transitions, 32 bits plus orientation and size. Both models receive identical side information.
