## R93 redistribution across worlds
H. With rho=.25 supplied, reallocating 40 four-pair blocks from five eight-block episodes to ten four-block episodes reduces R92 target regret.
T. Same 320 transitions, 160 endpoints and 160 midpoint slots. Reset orientation, drift and common-mode flag independently between episodes. Integrate supplied and frozen gaps via discretized likelihood convolution (step .001 and .00025). Compare 2,4,8 blocks per episode, 20,10,5 episodes. Replay R92 exact histogram results. Report world initializations and within-world resets separately.
D. PASS if four-block supplied gap upper below eight-block supplied lower, FAIL if strictly reversed else UNCERTAIN. Use likelihood rounding error envelopes and flag failed replay. Operational 1e−6 threshold descriptive.
C. More independent opportunities to avoid failure compete with fewer signs per orientation. Four-block comparisons may lose substantial evidence. World initialization cost is unknown.
U. Held-out worlds share the same law. No general resource advantage. R92 motivates this specific comparison.
