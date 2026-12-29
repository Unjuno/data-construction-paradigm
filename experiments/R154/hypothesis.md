## R154 Matched calibration
H. On global worlds, selecting the inverse on the prediction sample raises MSE by >.004 compared with selecting on independent views conditional on identical drift, law and sensor.
T. New 32 seeds 15400–15431 with new R147 fits. R153 sampling namespace 154, both laws, 8192 worlds each per seed. Two independent 16-view blocks A,B. Average losses of A,A and B,B (diagnostic, prediction), compare A,B and B,A. Same 192 transitions, paired worlds, two evaluations per arm. Include raw. Check center accuracy and independent global risk against raw.
D. Paired seed 95% t lower global own minus cross >.004 PASS, upper below FAIL else UNCERTAIN. Local exploratory.
C. Changes in inverse accuracy cannot explain differences since the same decisions are reused. Dependence may help local. Cross-block estimators still share drift.
U. Sample error and fit variation. No new world family, equal observation budget for this contrast only.
