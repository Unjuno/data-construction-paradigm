## R202 Shared schedule
H. With a gap pair reused for two conditionally independent trajectories, ordered triples distinguish R201 clocks, while sorting and a common unknown uniform slot permutation erase this distinction.
T. Enumerate 27x27 joint observations, .45,.75, R201 drifts and laws. Compare shared vs independent schedules, ordered, sorted and one common permutation marginalized over six. Report conditional TV and TV after uniform latent mixing, equal-prior Bayes accuracy. Verify marginals and explain reversal symmetry.
D. PASS if mixed ordered shared TV >1e-5 at each strength and maximum conditional TV for sorted, common permutation and independent cases <1e-10. FAIL if any condition reversed by >1e-10, otherwise UNCERTAIN.
C. Conditional differences may cancel on mixing. Uniform reversal ambiguity could persist even with many blocks.
U. No timing metadata. Tests distributional identifiability, not practical classification from a single pair.
