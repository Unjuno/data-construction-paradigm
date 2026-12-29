## R10 confirmation
Use [shared protocol](../R09/README.md) and confirm.csv. PASS. Shuffled minus joint .03071 [.02775,.03368]. Heat alone minus joint .02646 [.02316,.02976] descriptively replicates the pilot. Mean errors .27257 shuffled, .24186 joint and .26832 heat.

Self-audit. The permutation preserves the auxiliary training sample distribution exactly and leaves temperature paired. The network has learned a better temperature-gradient predictor under this budget. No flux labels or fitted target statistics enter training. The formula still comes from the experimenter. Pure extra supervision count is insufficient, but shuffled velocity is also unpredictable. Next use a deterministic counterfactual with unchanged population distribution.
