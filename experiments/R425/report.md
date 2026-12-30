## R425 — PASS
Cloud CPU Python NumPy SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Run 2.65 s including imports.

Control minus calibrated MAE at M=8 was −.00004796 [−.00004845,−.00004747], at 16 +.00002875 [.00002826,.00002924]. The estimated continuous crossover was 11.638 queries. Single, double and calibrated risks .00454250, .00331508 and .00443703. Alignment .004150. Paired 97.5% intervals integrate query noise and capture only calibration uncertainty. One-panel conditional risks reproduced R423 to 1e-12.

Both spend 64(M+1) bits. Margins convolve conditional on the same candidate for the doubled query. Calibration only sees change indicators. This is a comparison against a prespecified uniform allocation, with no test-based schedule choice. Persistent shared state structure enables reuse, while the candidate endpoints and active sampling remain supplied. A changing mode could bound total benefit even with unlimited reuse. Test that bound next.
