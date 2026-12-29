## R72 held-out size and budget scaling
H. The L=4 selected threshold 3 has lower regret at previously unused L=24 with B=8L² than with B=32L (both schedules start at B=128 at L=4).
T. R71 gate and model. Generate L=24 odd-target integer references by R50 method for k=−4..4. Verify even control by R49 and odd by separate forward probability recurrence. Evaluate all ten thresholds for B=768,4608. Keep target-aware best only for computing regret and compare fixed 8 and 32. Track transition counts and computational costs. No refitting.
D. Regret at 768 minus regret at 4608 >1e-6 PASS, below FAIL, UNCERTAIN within 1e-11 or verification error >1e-9.
C. Smaller budgets increase drift uncertainty; the magnitude of order effects also varies. L=24 is a held-out interpolation within the historical size range, extrapolation only relative to source L=4.
U. Single held-out size and two schedules. Results conditional on supplied models. No search over other sizes to select the test case.
