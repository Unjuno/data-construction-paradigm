import sys
import csv
from fractions import Fraction as F
import numpy as np
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==512*5
for n in (32,128,512,2048,8192):
    a = np.array([[float(F(r[k])) for k in ('five','free','nested','exact5','exact6','exactN')]
                  for r in rows if int(r['n'])==n])
    v = a[:,1]-a[:,2]
    print(n,a.mean(0),v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,511)*sem(v))
