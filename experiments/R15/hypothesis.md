## R15 exploratory source-only search
H. Selecting a transformation using one-step velocity validation improves 24-step thermal current transfer at 4x over a random candidate.
T. 16 seeds 1500–1515. R12 Gaussian scenes 1024 train, 256 validation, 512 independent test. Generate 12 candidates per seed with independent log-uniform scale [.2,3], three each of sin(z), z exp(-z²), atan(z), z/(1+abs(z)), z = scale times neighbor displacement. Keep linear features and fit five coefficients as R12. Choose minimum one-step velocity MSE. Compare first of randomly permuted pool, hand bounded R14, linear and uncorrected spring. Both selectors share full pool evaluation. Log all validation losses, candidate parameters and elapsed search time. No target-based ranking.
D. Primary random minus selected R13 capped error at 4x, paired 95% t interval lower > .002 PASS, upper < .002 FAIL else UNCERTAIN. Report 1x and 4x and sensitivity to seed descriptively.
C. Candidate grammar embeds symmetry and saturation. Hand prior may dominate. First candidate alone needs only one fit.
U. Variable pools and scenes, skewed differences, single law. No open-ended discovery claim.
