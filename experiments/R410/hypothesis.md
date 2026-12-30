## Fixed total supervision
H. With 512 total readout scans a balanced 256/256 split improves L32 endpoint MAE by >.003 vs 512 wide scans.
T. 256 independent frozen policies seeds 410000–410255. R409 two-site narrow. Nested prefixes of wide and narrow scan counts generated independently over calibration groups from their exact marginals using [410,seed,1/2]. Allocate narrow 0,32,64,128,256,384,448 of 512. For both classes present maximize empirical within-symbol wide minus narrow success rate, missing class estimated zero. Uniform action ties. Evaluate true miss, false alarm and MAE. Check integer score scaling and equal budget. Other allocations exploratory.
D. Paired fit t 95% interval on wide-only minus balanced above .003 PASS, below FAIL else UNCERTAIN.
C. Small per-symbol groups may lack narrow data. Sharing narrow information might help because its support is independent of symbol. Acquisition assumes access to both labeled environments.
U. Same analytic decoder and privileged source policy. No simulator wall-time claim. Only readout scan count is matched.
