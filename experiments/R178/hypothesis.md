## R178 Group size transfer
H. At size 8 subtracting within-group covariance divided by size from between-group covariance before absolute value reduces persistence MSE by >.0005 relative to frozen R177.
T. Fresh 17800–17831 R177 protocol, sizes 8,16,32,64,128 with fixed 8192 observations. Compare frozen vs corrected score using same .0005 cutoff, pooled and adaptive. Verify uncorrected matches R177. Audit .25 corruption separately.
D. Seed paired 95% t lower frozen minus corrected on persistence at 8 >.0005 PASS, upper below FAIL else UNCERTAIN. Zero variance UNCERTAIN.
C. Cancellation may occur. Within covariance estimates sampling noise only for conditionally independent groups. Score can change despite fixed latent contrast.
U. New data, identical labels and observations per arm. No adjustment to threshold or group boundaries.
