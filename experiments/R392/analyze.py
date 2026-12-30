import csv
import sys
import numpy as np
from fractions import Fraction as F
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.reader(f))[1:]
x = np.array([[float(F(v)) for v in r[2:]] for r in rows]).reshape(256,3,5)
print(x.mean(0))
for h in range(3):
    v = (x[:,h,1]+x[:,h,2])/2-x[:,h,3]
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,255)*sem(v))
