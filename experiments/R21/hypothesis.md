## R21 fixed-width count channels
H. Flip-count advantage persists after both counts are compressed to four bits using only their source marginals.
T. R20 finite sums n=16,64,256,1024. For b=1 and n/2 map each count to floor(16 times midpoint marginal CDF), clipped to 0..15. Use known uniform prior and source likelihood only for bin choice. Decode with posterior mean from bin likelihood. Report occupied codes, entropy, uncompressed risk, and saturation min(count,15) control. Check against R20 and normalization.
D. Primary compressed half-horizon minus compressed flip Bayes MSE at n=1024. PASS > .00005, FAIL below, UNCERTAIN within 1e-10 or normalization residual >1e-9.
C. Matching fixed-width output does not match entropy, sensor access or internal counter memory. Saturation may erase the advantage.
U. Numerical finite sum, no prior shift. No claim of optimal quantization.
