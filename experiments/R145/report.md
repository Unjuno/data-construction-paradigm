## R145 opposing phase changes
PASS. Mean absolute population MSE change .000797 [.000592,.001003] versus signed .000111 [−.000244,.000466]. Nineteen models worsened and thirteen improved. Range −.001880 to +.002339. Mean Bayes risk change −.000022 and mean excess change +.000134 [.000036,.000231]. Mean cross-phase penalty of the aligned posterior .000245. No shifted summary required the fallback.

Self-audit. Paired test replay, marginal binomial checks, joint mass and direct decomposition passed. Compressed single-view TV averaged .02932. The absolute change is between population risks for one fitted model, not between individual predictions. Phase offsets do not discard all temporal structure. Next remove order among counts while keeping the same counts.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. integrated.csv training replay 8.903 s and audits 1.123 s plus shared table setup. R144 exposures unchanged. No target data fitted.
