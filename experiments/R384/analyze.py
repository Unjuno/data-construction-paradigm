import csv
import sys
import numpy as np
from fractions import Fraction as F
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==768
for n in (512,2048,8192):
    x = np.array([[float(F(r[k])) for k in ('five','free','nested','aug5','aug6','augN')]
                  for r in rows if int(r['n'])==n])
    print(n,x.mean(0))
    for v in (x[:,2]-x[:,5],x[:,4]-x[:,5]):
        print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,255)*sem(v))
