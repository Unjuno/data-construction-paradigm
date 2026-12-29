## R104 minimax bit or abstention
H. One bit with robust decoding can reduce worst-case target excess MSE by >1e−9 vs the original frozen zero threshold over mismatch [0,.25].
T. R101 threshold grid including an extra no-bit option. Fit each decoder and allocation at mismatch .25. For fixed actions compute exact conditional losses at both endpoints with R102 integration, using the source scale to select minimum worst case. Check whether upper endpoint is worst for selected policy, hence certifying minimax within grid by the endpoint Bayes bound. Audit transfer after selection with R91 target scale. Replay R103 tuned zero at .25. Include no-bit costs and a sensitivity analysis at mismatch .5.
D. Worst-case frozen zero minus selected above 1e−9 PASS, below FAIL, within 1e−13 UNCERTAIN.
C. A gain may be due only to retuning the decoder. Source and target share rankings. Auxiliary costs may dwarf benefit.
U. Bounded family shift is assumed. No population guarantee outside this model. Count 4096 auxiliary transitions per acquired bit, zero for abstention.
