import csv
import sys
from fractions import Fraction as F
import numpy as np
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert [(int(r['seed']),int(r['h'])) for r in rows]==[(s,h) for s in range(395000,395256) for h in (0,1,2,4,8)]
a = np.array([[float(F(r[k])) for k in ('raw','fixed','full','adaptive','mean_alpha')] for r in rows]).reshape(256,5,5)
print(a.mean(0),a.mean((0,1)))
for k in (0,1):
    v = (a[:,:,k]-a[:,:,3]).mean(1)
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,255)*sem(v))
