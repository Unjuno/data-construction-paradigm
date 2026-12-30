import csv
import sys
import numpy as np
from fractions import Fraction as F
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==256
x = np.array([[float(F(r[k])) for k in ('raw','averaged','even','chosen','use')] for r in rows])
print(x.mean(0))
for v in (x[:,3]-x[:,0],x[:,4]):
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,255)*sem(v))
