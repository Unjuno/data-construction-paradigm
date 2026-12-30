import csv
import sys
from fractions import Fraction as F
import numpy as np
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert [(int(r['seed']),int(r['j'])) for r in rows]==[(s,j) for s in range(403000,403512) for j in range(4,9)]
for r in rows:
    assert r['chosen']==r['half' if F(r['advantage'])>0 else 'raw']
x = np.array([[float(F(r[k])) for k in ('raw','half','gate','chosen','use')] for r in rows]).reshape(512,5,5)
print(x.mean(0),x.mean((0,1)))
gain = x[:,:,2]-x[:,:,3]
rest = gain[:,[0,1,3,4]].mean(1)
slope = gain[:,2]-rest
def interval(v,level):
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(level,511)*sem(v))
interval(gain.mean(1),.9875)
interval(slope,.9875)
for p in (0,.1,.2,.5):
    interval(rest+p*slope,.975)
if slope.mean()!=0:
    print('root',-rest.mean()/slope.mean())
print([sum(float(r[k]) for r in rows) for k in ('cv_s','gate_s')])
