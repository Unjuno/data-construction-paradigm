## Data-driven symmetry choice
H. At equal weights over R385 laws, within-budget validation beats always raw by >.0005 while reducing raw regret at zero bias by >.003.
T. 256 fresh frozen nested policies as R385, seeds 386000–386255. Independent streams [386,seed,h] for the same five query mixtures. Split 512 scans into 384 train and 128 validation. For each frozen encoder fit raw and cyclic readout on train and select by pooled unshifted validation success, averaging uniformly over tied layouts. Ties between methods prefer raw. Refit winner on all 512, compare always raw and always averaged refit. Record choices, oracle and risk. No bias inputs for selection.
D. Bonferroni paired 97.5% t intervals across paths for raw minus chosen at equal mixture weights and at zero above .0005 and .003 PASS, either upper below FAIL else UNCERTAIN.
C. Validation may lack power for weak bias or uniform starts. Results depend on law weighting and split. No extra target scans, extra computation.
U. Same privileged source constraints. Within each law, readout training and evaluation are stationary. No generalization to test-time change assumed.
