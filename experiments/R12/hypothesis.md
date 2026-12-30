## R12 wave-only rollout pilot
H. Learning the local one-step velocity law transfers to unseen six-step heat current better than ignoring mechanical heating.
T. Fixed 8 seeds 1200–1207. R09 world, independent 1024 Gaussian training scenes, 512 test. Fit local ridge (penalty .001, no intercept) predicting next velocity from current velocity and left/right relative displacement, with or without cubic terms. Repeat on own predictions. Supply drift, drag-to-heat conversion, diffusion and current specification. No future thermal supervision. Compare passive diffusion, known linear spring ignoring nonlinear correction, exact simulator. Evaluate 1,6,24 steps. Time generation, training, inference and verification separately.
D. Primary passive minus linear-feature learned MSE (current divided by .1), horizon 6. Paired two-sided 95% t lower > .01 PASS, upper < .01 FAIL, else UNCERTAIN. Other comparisons descriptive.
C. Supplied physics and locality may dominate. Known approximate law may suffice. Cubic extrapolation may diverge. Record nonfinite predictions as failure without filtering.
U. One law, small joint scene sample, noisy single-run timings. No runtime advantage presumed.
