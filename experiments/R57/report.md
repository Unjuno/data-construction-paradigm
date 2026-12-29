## R57 identical duplicate distributions
PASS. At c=.4, actual error .41, shared calibration excess over its own oracle was .0000315352. Separate groups reduced risk by .0000295816. The shared method exceeded no probing by .0000269465. At c=.5 separate calibration still lost to no probes.

A fair direction XOR a common error remains fair. With independent .05 report errors, either off-diagonal joint probability equals .0475, and each diagonal .4525, regardless of c. No estimator using just such independent pairs with newly randomized truths can identify c. The single-report error is .05+.9c. Two independent error groups restore disagreement 2e(1−e). This distinction concerns common causes, not the number of reports.

Self-audit. Checks enumerate the joint law and integrate all 257 disagreement counts. This assumes access to supplied calibration events and independent groups. In deployment, mixed pairs already share a global order and can provide independent reports without an external calibration supply. Test the cost of obtaining them under a fixed read ceiling.

R25 environment. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. common.csv repeats .488 s for one shared lookup-table construction including L=4 model, excluding long evaluation. No random seeds.
