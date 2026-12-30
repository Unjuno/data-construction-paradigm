## R217 Exchange intervention
H. Forcing reversal in diverse discovery recovers >.02 shifted accuracy vs R216 diverse / diverse.
T. Diagnostic replay R216 seeds and classifier data, fixing diverse classifier throughout. Set exchange to reversal regardless of score and rerun greedy only for identity failures. Verify replayed predictions against archived scores for all seeds, and verify corrected codes on already-correct cases. Compare to single discovery. Cost includes activating search after identity.
D. Paired seed 95% t lower corrected minus diverse above .02 PASS, upper below FAIL else UNCERTAIN. Stop on replay mismatch.
C. Diverse training may independently degrade map quality. Oracle supplies knowledge and more search to failed cases.
U. Post-hoc mechanism probe on same data, not independent confirmation. No guarantee that exchange correction can be learned.
