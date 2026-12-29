## R102 confirmation on new auxiliary histories
Joint PASS. Zero minus selected accuracy .087963 [.085737,.090189]. Zero minus selected scaled target MSE 3.686e−9 [2.749,4.624]e−9. Paired 97.5% seed intervals. Mean gaps 2.138362 and 2.134675 millionths. The gain is small compared with deployment MSE and the auxiliary acquisition cost.

Self-audit. Generated 262144 diagnostic histories by sampling sufficient count types, not raw trajectories. Both thresholds shared evidence. Conditional downstream losses used the same nominal posteriors for decisions and predictions under either true family. True family entered only simulation and evaluation. Reweighting by nominal channel recovered R101 within 1e−14. Independent auxiliary sampling tests numerical reproducibility, not robustness to an incorrectly matched family or prior. Next decouple auxiliary and deployment mechanisms.

R25 CPU. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. confirm.csv setup .980 s, categorical sampling .687 s. Deployment acquisition requirements identical to R101. Cutoffs are stored in hundredths.
