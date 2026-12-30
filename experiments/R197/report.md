## Horizon stability — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup .32 s. L32 target timing includes redundant validation against R158. All times single measurements, not a scaling estimate.

|L|Target steps|Crossing|Min derivative|Spacing 5 penalty|Target s|Audit s|
|---|---|---|---|---|---|---|
|16|256|.149149|.002449|−.000210|.038|.059|
|24|576|.135722|.003093|−.000211|.189|.057|
|32|1024|.129534|.003441|−.000208|1.122|.084|
|48|2304|.123680|.003805|−.000203|3.703|.059|

Exactly one numerical interior crossing per scale, agreement within 3e−18 on checks. Self-audit. L affects both observation dispersion, explicit scale metadata and target probabilities. Frozen source coefficients and 96 observation transitions unchanged. The crossing passes spacing-four retention .1296 between L24 and L32. A shift of the boundary can therefore reverse a fixed observation choice. Isolate the three scale effects.
