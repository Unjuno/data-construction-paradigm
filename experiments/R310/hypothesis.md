## Does synthetic noise help placement?
H. Adding 5% spurious training detections improves pair-greedy intermediate MAE by >.005 on identical underlying panels.
T. Independent seeds 310000–310255. R309 mixed panels and hidden permutation, pair-greedy only. Nested 0,.01,.025,.05,.10,.20 additive detection rates using common uniform variates. Reset tie-break stream to same seed per arm. Freeze placements before scoring clean L12 shifts 0,8,2,4,6,−4,12. Track source and intermediate MAE, exposure diversity (number of distinct correct-bin starts covered twice), timing.
D. Paired seed t 95% interval clean minus .05 intermediate MAE wholly above .005 PASS, below FAIL else UNCERTAIN. Other doses exploratory.
C. Spurious hits may act as a surrogate single-hit objective and change selection; altered training scores could also hurt. No claim about noisy deployment.
U. Known event width and same training size. Artificial corruption does not add simulator calls.
