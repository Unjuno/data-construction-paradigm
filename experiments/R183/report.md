## Two references — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Generation 5.75 s for all paths and controls, reads plus audit .72 s. Per world 12 triple reads vs four original, 96 transitions paired or 288 independent.

|Worlds|Paired spacing 3|Independent spacing 3|Paired overall|Independent overall|
|---|---|---|---|---|
|16|.618|.437|.731|.601|
|64|.834|.583|.862|.718|
|256|.985|.826|.971|.854|

Primary .98535 [.97677,.99393]. With no temporal dependence overall accuracy .328 paired, .329 independent at 256. Local expected equality decreases with d through positive terms in rho^d and rho^(2d), whereas global equality is constant. Verified mixed ordering by enumeration. 
Self-audit. Time references do not duplicate candidate intervals, but share positions including initial counts. Independent controls also change latent draws. Aggregated equality ranking uses no labels, but reference selection uses known candidate order. No prediction gain established. Test the same read count as the original sensor.
