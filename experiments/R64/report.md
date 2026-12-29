## R64 negative transfer
PASS for harm. At period 128 cumulative selection exceeded fixed blend risk by 3.4891e−7 [3.4133e−7,3.5648e−7]. In the stable case it improved by 1.7542e−7. Rolling excess at period 128 was 2.9693e−7 with 4.9199e−7 in the first halves of 128 blocks and 1.0186e−7 in the latter halves. Even the one-switch case showed excess for both selectors.

Self-audit. The schedules share per-law draws and balance starting mechanisms. All predictors have 8192 reads per prediction. Only generation and scoring use schedule information. Explicit stable prefix checks passed. Hard selection can be worse than averaging even under random choice, by convexity. Test probabilistic combination on stochastic schedules rather than treating these excesses as pure lag effects.

R25 environment. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. switches.csv stores conditional expected losses by half-block position aggregated across four blocks. Decision timing 1.921 s across all simulated conditions, repeated per half, excluding source training and simulation.
