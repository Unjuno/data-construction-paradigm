import csv
import sys
from fractions import Fraction as F
import numpy as np
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert [(int(r['seed']),int(r['distance']),int(r['j'])) for r in rows]==[(s,d,j) for s in range(406000,406256) for d in (7,8) for j in range(4,9)]
x = np.array([[float(F(r[k])) for k in ('original','margin','score')] for r in rows]).reshape(256,2,5,3)
for d in range(2):
    a,b,s = x[:,d].transpose(2,0,1)
    print(7+d,a.mean(),b.mean(),(s>8).sum(),(b<0).sum(),b.mean(0))
    v = (-b if not d else b-a/2).mean(1)
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,255)*sem(v))
print(sum(float(r['seconds']) for r in rows))
