## R100 constructing the diagnostic
H. A single bit constructed from 64 unlabeled auxiliary worlds gives R99 adaptive gain over equally informed fixed actions above 1e−8.
T. Same family as deployment, independent rate redrawn uniformly from .05,.5 per auxiliary world. Each world uses eight four-pair blocks. Classify by sign of summed marginal log likelihood ratio, using quantization .01 per world and fair ties. Compute exact discrete score distributions by convolution conditional on family. Use the actual asymmetric channel in both decoding and action. Include 1,8,16,32,64,128 worlds. Verify normalization, single-world total variation identity for unquantized MAP, and R99 .90 replay. Report costs, rate independence and value over signal-only.
D. At 64 best fixed minus adaptive >1e−8 PASS, below FAIL, within 1e−12 UNCERTAIN. Failed checks at 1e−9 UNCERTAIN.
C. Shared family despite independently redrawn rate is a strong auxiliary access assumption. Classifier uses human-specified likelihoods. Auxiliary worlds are not free.
U. Quantized classifier itself is the tested mechanism. Numerical discrete sums, no sampling intervals.
