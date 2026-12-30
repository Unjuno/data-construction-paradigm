## R204 Equality compression
H. At 256 views Bayes accuracy loss from retaining only two adjacent equality bits is below .01 for both strengths.
T. New seeds 20400–20431 and R203 sample counts, paired raw and four-category likelihoods. Compare order-erased bit sum and one adjacent bit as controls. Check probability normalization and exact equality of class distributions in order-erased and one-bit controls conditional on drift and law after averaging over schedules at the distribution-of-probability-vectors level. Report realized and posterior accuracy and inference cost. 
D. Paired seed 97.5% t intervals raw minus two bits. PASS if both upper below .01, FAIL either lower above, otherwise UNCERTAIN.
C. Equality loses drift and transition details. Asymptotic identification alone does not bound the finite-sample gap.
U. Known likelihood upper benchmark, two bits vs 27 raw categories per view before count compression. No model discovery claim.
