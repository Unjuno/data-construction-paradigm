## R360 — FAIL
Cloud CPU NumPy SciPy scikit-learn, three workers. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
Unit MAE at widths 2/4/10 .063553/.065966/.085234 vs selected .063825/.065966/.085710. Overall .071585 vs .071834. Gain −.000249 [−.000610,.000112]. Upper bound below .0003 rejects the specified improvement, while the sign is uncertain. Five of eight fits varied mass. Of 24 selections, 19 used unit and five used 1.5. Choices were frozen before target generation.

Per fit 3932160 training and 245760 shared validation readings. Worker seconds 22.42 fitting, 2.60 validation preparation, 235.61 selection and 110.48 deployment of unique arms excluding target simulation and scoring. Transmitted bits 480/240/96, but 1920 readings per calibration and 16 per query throughout. Search added cost with no demonstrated benefit. At fixed bandwidth, test a direct sparse sensor next.
