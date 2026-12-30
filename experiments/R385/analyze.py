import csv
import sys
import numpy as np
from fractions import Fraction as F
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==1280
for h in (0,1,2,4,8):
    x = np.array([[float(F(r[k])) for k in ('raw','augmented','oracle')]
                  for r in rows if int(r['h'])==h])
    v = x[:,1]-x[:,0]
    print(h,x.mean(0),v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,255)*sem(v))
