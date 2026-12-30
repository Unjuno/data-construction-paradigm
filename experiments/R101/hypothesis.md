## R101 decision-oriented one-bit construction
H. Moving the signal threshold to minimize total adaptive source MSE improves target MSE over the R100 zero threshold by more than 1e−9.
T. Fixed 64 auxiliary worlds at R100 cost. Candidate log odds thresholds −3 to 3 by .25, fair ties. Choose first minimum adaptive gap scaled by R91 source weights before reading target weights. Compare zero, best fixed receiving the selected signal and no diagnostic. Log all thresholds and costs. Verify zero replay and monotonicity.
D. Zero minus selected target gap >1e−9 PASS, below FAIL, within 1e−13 UNCERTAIN.
C. Source and target differ by a positive scalar only. This tests decision-oriented quantization in a known model, not independent transfer. A rare signal can change actions yet harm decoding.
U. Numerical population search. No global optimum outside this grid claimed.
