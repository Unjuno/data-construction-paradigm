## R214 Crossed transfer gap
H. At L32, 256 views, changing strength from .60 to .75 increases informed-minus-source automatic accuracy by >.04.
T. Replay R213 fits. Fresh 1024 worlds per seed with common state indices across L12/32 and strengths .45/.60/.75. Nested 64 and 256 views per cell. Evaluate automatic and equality source classifier, known-law posterior accuracy and realized accuracy. Primary gap uses posterior mean maximum minus realized source accuracy. Check replay against R213 codes. 
D. Paired seed t 95% lower gap increase >.04 PASS, upper below FAIL else UNCERTAIN.
C. Extra views sharpen the known-law classifier more than a fixed nonlinear readout. Drift scaling may be secondary. 
U. Same fits, fresh tests. Posterior and realized accuracy estimates share samples but use different noise sources. No adaptation or retraining.
