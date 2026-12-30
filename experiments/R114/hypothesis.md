## R114 what must remain fixed?
H. (1) At fixed layout, learned partition improves MSE but worsens MAE vs parity. (2) The MSE benefit is smaller when layout changes independently between source sizes.
T. Seeds 11400–11431. Same R113 samples with .5 copying. Hold L=4 layout and discovery fixed across both conditions. Change permutation independently at 6,8,10,12 or keep fixed. Compare parity, L=4 matching, and re-matching first 256 rows per size. Test at L=32 with unchanged aggregate features. Log cut fraction per size and discovery cost, recheck fixed pipeline and aggregate invariance.
D. Joint PASS if three paired 98.34% t intervals strictly positive for fixed parity minus learned MSE, fixed learned minus parity MAE, and fixed minus changing MSE gain over parity. FAIL if any strictly negative else UNCERTAIN. Re-matching descriptive.
C. Only source moment fits depend on layout. A single well-partitioned size can bias a fitted slope when other sizes are partitioned poorly. Absolute and squared losses favor different estimators.
U. Independent paired seeds, same family and deployment prior. No claim about adaptation from unseen test slots.
