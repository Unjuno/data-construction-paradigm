## R411 — PASS
Cloud CPU, Python, NumPy, SciPy and scikit-learn. Run OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv.

With 64 narrow scans shared across symbols, mean endpoint MAE was .060111. Paired reductions against separate estimation with 64 and 256 narrow scans were .002846 [.002637,.003055] and .001199 [.001030,.001368] respectively (97.5% each). At 64, false alarms fell from .05138 to .00996 while misses rose from .67057 to .67936. Wide-only arms agreed exactly. No optimal allocation claim.

Each arm uses 512 full scans (16384 potential binary readings), with nested count simulation, R400 source policy and eight query readings. Pooling exploits known group independence checked analytically. Only layout choice uses training counts, with exact risk reserved for evaluation. No new endpoint labels or timing inputs. The learned behavior is discrimination under a supplied long-time law. This does not establish transfer to unseen physics. R412 changes conditional geometry to challenge the sharing assumption.
