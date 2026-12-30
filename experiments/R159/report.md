## Crossed shift — FAIL
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Setup 16.05 s and cumulative evaluation 8.06 s.

|Observation / target|Single|Equal|Mixture|Mixture signed bias|Mean within-seed residual variance|
|---|---|---|---|---|---|
|.6 / .6|.027037|.035229|.027854|−.113675|.014755|
|.6 / .9|.066034|.084103|.067163|−.246143|.006399|
|.9 / .6|.076018|.081610|.078824|−.254283|.012968|
|.9 / .9|.151025|.159846|.155335|−.386752|.004571|

Target-only minus observation-only −.011661 [−.019244,−.004077]. Interaction .037202 [.033137,.041268]. Each seed satisfies the MSE identity. Signed bias is prediction minus target.
Self-audit. Same simulated initial variables and random draws, switched targets enter scoring only. Both shifts increase underprediction. The interaction includes the algebra of squared error and does not establish a mechanism in the model. The local subset is an audit, unavailable at inference. Test if raw data can distinguish the laws with an informed observer.
