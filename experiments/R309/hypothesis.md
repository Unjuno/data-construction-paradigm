## Local cluster filtering without clean panels
H. At 5% spurious training detections, retaining strong covariance edges improves MAE by >.01 versus positive covariance alone.
T. 128 fresh seeds 309000–309127. R308 setup at .05 with noisy ordering AND noisy supervised fitting, clean evaluation. Cross positive covariance vs threshold at 10% of maximum off-diagonal positive covariance with whole-row filtering vs retaining the densest four-site window per row (leftmost tie). Compare noisy pair-greedy. Primary comparison uses densest window on both. Disclose geometric prior, timing, training cost, and count of informative retained panels.
D. Paired 95% t interval unthresholded minus thresholded MAE wholly above .01 PASS, below FAIL else UNCERTAIN.
C. Thresholding may disconnect sparse true edges. Densest windows add false interactions. Test sensors remain clean to isolate training noise.
U. Simulated noise model, known event span. Threshold exploratory and fixed before execution.
