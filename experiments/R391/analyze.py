import csv
import sys
import numpy as np
from fractions import Fraction as F
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.reader(f))[1:]
x = np.array([[float(F(v)) for v in r[2:]] for r in rows]).reshape(256,3,5)
print(x.mean(0))
for k in (0,4):
    v = x[:,1,k]-x[:,1,2]
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,255)*sem(v))
