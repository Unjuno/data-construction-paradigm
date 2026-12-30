## R58 inference without separate calibration
PASS. Fixed-eight uniform mean loss .004540073 vs .004550825 under the .05 assumption, gain .000010752. Mean-error plug-in .004541437. Using signed lead alone for the order component .004540340. Perfect noise knowledge .004533980. Lead-two integrated .004543304. No probes .004570818. At e=.5 fixed-eight integrated .004595684 was worse than skipping probes.

The hidden noise rate is constant per deployment. Conditional on h reports with lead k, integrate the two report likelihoods separately over the prior before taking their ratio. The lead-only comparator discards h only for direction estimation while retaining drift observations. At fixed depth, two histories of equal lead can imply different confidence. Most gain over assuming low noise is already available from the mean-rate control.

Self-audit. Known prior and supplied drift law remain privileged. Joint inference costs no outside reports, but consumes one read for each extra midpoint. The benefit is prior-specific. Direct enumeration at B=6 verified integrated posterior probabilities and loss, and R57 no-probe replay passed. Next replace the supplied noise distribution with empirical order calibration on short episodes.

R25 environment. python check.py then OPENBLAS_NUM_THREADS=1 python run.py fresh.csv and python analyze.py fresh.csv. joint.csv includes per-error risks, oracle and transition charges. No sampling seeds.
