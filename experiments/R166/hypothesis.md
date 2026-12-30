## R166 Hidden persistence
H. With 64 independent diagnostic triples, nearest estimated policy loses <.001 pooled MSE vs informed nearest.
T. R165 frozen endpoints, new L32 test namespace 166, 4096 worlds per strength and seed. For 1,8,64,256 independent auxiliary worlds per sensor since ordering is hidden use the average over all three unordered count pairs. Calibrate via linear interpolation of empirical mean statistic from 4096 L12 source triples per endpoint. Clip weights to [0,1], choose higher source above .5. Use 1024 independent diagnostic batches per seed and regime. Compare informed nearest, estimated nearest, estimated fixed 4x5 and constant midpoint fixed 4x5. Integrate over prediction sample via quadratic loss moments.
D. Seed paired 95% t upper estimated minus informed at 64 below .001 PASS, lower above FAIL else UNCERTAIN.
C. Nonlinear statistic, drift and scale shift bias calibration. Known common persistence across worlds assumed. Fixed design may suffice.
U. Each diagnostic costs six extra transitions, sources additional. New test data, reused fits. Report routing and weight error.
