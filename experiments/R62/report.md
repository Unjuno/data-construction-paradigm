## R62 cost audit
PASS at 4096. Gains over learned and plug-in were respectively 3.223e-7 [3.019e-7,3.427e-7] and 1.644e-7 [1.517e-7,1.771e-7]. At 2048 only the learned comparison favored paid diagnosis. At one deployment the plug-in beat diagnosis by .00128652. This is a grid audit, not an exact break-even estimate.

Each group spends 2048 reads on diagnosis (128 episodes) and the rest on predictions. At M=4096 half the predictions have 8191 reads and half 8192. For static policies physical transitions total 2M(8192−8). The matched-read adapted group executes 2048 fewer transitions since a diagnostic read is half a probe and the removed reads bought endpoints. These are simulated process costs; oracle integration is offline.

Self-audit. Archived decisions and source models are reused. R61 uncharged risks replayed within 1e-13. The decision threshold is conditional on a stable mechanism and does not account for correlated deployments. Previous predictions already produce reports. Reuse them causally and include a fixed prediction average as a stronger baseline.
R25 environment. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. budgets.csv holds group-level costs repeated for each seed and law. Source costs as in R61.
