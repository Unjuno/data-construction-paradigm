## R70 static comparator audit
H. The fixed R69 lead-three policy still improves over all static depths at the same read budget and cap.
T. L=32, B=8192, equal R68 law mixture, fixed depths 0 through 32 inclusive. Optimize static depth with target risk explicitly available to that comparator. Integrate count likelihoods as in R68. Report known and unknown mechanism optima, per-depth drift and order penalties, R68 replay and expected physical costs. Compare with archived R69 threshold 3. No threshold reselection.
D. Minimum fixed unknown risk minus gated risk > 1e-7 PASS, below FAIL, UNCERTAIN within 1e-11 or R68 replay fails at 1e-9.
C. A static depth between 16 and 32 could eliminate the apparent advantage. A known-mechanism comparator has extra information.
U. Deterministic comparator audit on the same world, not an independent validation. No inference about optimal stopping.
