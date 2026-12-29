## R47 price sensitivity
FAIL. At unit midpoint price, clipped endpoint minus joint risk was −.005638 (.912465 vs .918103). The joint channel still retained more law information (.05019 vs .02507 bits). The sole sign change on the grid was between .76 and .77. The charged sensor used 170 original and 128 shifted windows at unit price, costing 1022. Zero-code probability rose from .67595 at zero price to .75658.

Self-audit. This is a marginal pricing scenario, not a hardware measurement. Common endpoint and reset costs are folded into the base price. Both phase budgets are fixed; allocation freedom may change the ranking. More law information does not ensure lower terminal error when rate information is lost. Next optimize allocations for both channels under identical search budgets.

R25 environment, no seeds. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. prices.csv uses integer cents. R46 replay and componentwise nonincreasing window counts verified. Max residual 2.11e-14.
