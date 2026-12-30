## R122 deployment without drift labels
H. The R120 population-selected equality partition remains within .001 MSE of the best one-bit mapping when drift is hidden at 64 probes.
T. L=32, original prior over drift and law, orientation given. For every R119 mask compute exact binomial totals under each drift and law and integrate posterior risk when given only the count and orientation. Compare 1,8,64,256 probes, no bit, uniform masks, equality and post-hoc best. Validate against R118 after restoring drift, and group complementation symmetry. Report posterior drift and law MSE separately. Preserve all mask scores.
D. At 64 equality minus minimum gap below .001 PASS, above FAIL, within 1e−10 or failed checks UNCERTAIN. Deployment optimum is a diagnostic bound, not a selection rule.
C. Equality is symmetric under reflection and cannot reveal drift sign. Orientation is supplied independently. Joint allocation across different masks is outside this comparison.
U. Known law and hit tables in readout. Finite integration only.
