## R171 Unlabelled shrinkage
H. Adaptive shrinkage beats both always-peer and always-pooled by >.0001 on equal mixture of homogeneous and iid deployments.
T. Seeds 17100–17131. R170 training and iid draws. Homogeneous groups take first 4096 worlds per strength in contiguous order. For each deployment separately estimate signal fraction from variance of 128 means of 64 raw equality scores minus average within-group unbiased variance divided by 64, divided by between-mean variance. Clip to [0,1], zero if undefined. Blend R169 peer weights with their pooled mean using this fraction. Compare fixed half blend and midpoint. No test labels in estimator.
D. Paired seed 97.5% two-sided t intervals on each baseline minus adaptive averaged over deployments. Both lower bounds above .0001 PASS, any upper below FAIL else UNCERTAIN.
C. Reliability for equality need not optimize prediction. Requires many groups, common group structure within deployment.
U. New data, transductive access to full deployment for adaptive and pooled. No online claim.
