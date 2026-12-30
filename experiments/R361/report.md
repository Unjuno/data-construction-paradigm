## R361 — FAIL
Cloud CPU NumPy SciPy scikit-learn, three workers. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Pooled, fixed, cycling expected MAE .067777/.108689/.093850, mean active bits 24.04/5.74/5.69. Pooled minus cycling −.026072 [−.029677,−.022468] missed the −.005 margin. Fixed minus cycling .014840 [.011583,.018097] passed. Cycling improves spatial coverage without increasing mean positive count. A specific phase may be unusually weak.

All 160-site masks and risk checks passed. Source readings 3932160 per fit. 160 bits per calibration, simulated 1920 readings pooled vs 320 sparse plus 16 per query. Common full tapes generated for paired comparisons. Worker seconds 8.13 source, 11.15 training, 14.88 common, 91.31 joint search excluding target generation and scoring. Zero fill conflates missing and inactive. Test nonuniform source-informed allocation next.
