## R38 independent confirmation
PASS. With 64 labeled calibration examples, independent pairing lowered normalized terminal error by .17640 [.16336,.18943] and raised original-phase error by .20731 [.19728,.21734] (97.5% intervals). Four-bit terminal .68013 was worse than independent one-bit .60860. Four-bit original .58256 was worse than shared one-bit .56872. This comparison uses separate bin means without regularization. It does not demonstrate an information gain from compression.

Self-audit. Selection sees only paired codes. Seed-separated calibration uses privileged simulator expectations. Repeated discrete observations are natural under independent sampling. Integration over all fresh draws avoids selecting on test data. Full readout may have too few samples per state. Next isolate the first-channel exposure advantage, then vary calibration size.

R25 environment. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. finite.csv includes oracle checks and calibration risks; selection_s includes view generation and both searches once per seed (.442 s total), repeated for each method and target. R36 direct mask checks passed.
