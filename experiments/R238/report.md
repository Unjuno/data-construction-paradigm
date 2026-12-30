## R238 — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Single → mixture .63615 → .60255 at .35 and .63258 → .69771 at .85. Mean gain .01577 (95% CI .01256 to .01898). Mixed fitting cost 7.92 s including menus, audit 5.12 s. Direct binomial check passed.
Target-fitted common and separate threshold ceilings averaged .66490 and .72324. Separate mean cuts were 8.125 and 2.203. Only these diagnostic ceilings used target labels. The trained cut fell from 5.828 to 4.547. Average improvement conceals harm at low strength. This identifies a calibration conflict for this feature, without establishing a universal information bound. Test source interpolation with explicit strength metadata next.
