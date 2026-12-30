## R392 — PASS
Cloud CPU NumPy SciPy, OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.
At 1/16 on fresh paths, raw .023506, full .035926, three-quarter .014990, raw tie-break .015340 and orbit-only .015346. Registered contrast .010118 [.009447,.010789]. At 1/8 respective losses .021284/.072314/.013252/.012819/.012845. Orbit-only and lexicographic are close in these means, without an equivalence claim. Uniform orbit-only and full matched as expected.

256 paths × 8192 source labels and three sets of 512 paired full scans. No extra data for phase. All lexicographic and orbit winner assertions passed. The frozen code still uses known source constraints. Raw tie resolution restores phase within an orbit but cannot repair wrong strict shape rankings. Compute the exact population limitation.
