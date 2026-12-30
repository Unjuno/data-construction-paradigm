import csv
import sys
from fractions import Fraction as F
import numpy as np
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert [(int(r['seed']),int(r['n'])) for r in rows]==[(s,n) for s in range(381000,381512) for n in (128,8192)]
def values(k):
    return np.array([float(F(r[k])) for r in rows]).reshape(512,2)
five,six,nested = [values(k)/77309411328 for k in ('expected5','expected6','nested')]
assert (nested<=five).all()
for x in (five,six,nested,values('penalty'),values('brier5'),values('brier6')):
    print(x.mean(0))
for v in (six[:,1]-six[:,0],six[:,1]-nested[:,1]):
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,511)*sem(v))
