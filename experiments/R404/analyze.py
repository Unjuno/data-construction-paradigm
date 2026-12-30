import csv
import sys
from fractions import Fraction as F
import numpy as np
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert [(int(r['seed']),int(r['j'])) for r in rows]==[(s,j) for s in range(404000,404256) for j in range(4,9)]
for r in rows:
    assert r['chosen']==r['half' if F(r['advantage'])>0 else 'raw']
x = np.array([[float(F(r[k])) for k in ('raw','half','gate','chosen','use')] for r in rows]).reshape(256,5,5)
print(x.mean(0),x.mean((0,1)))
v = (x[:,:,3]-x[:,:,0]).mean(1)
print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,255)*sem(v))
print([sum(float(r[k]) for r in rows) for k in ('cv_s','gate_s')])
