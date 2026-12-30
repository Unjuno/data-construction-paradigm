import csv
import sys
import numpy as np
from fractions import Fraction as F
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert [(int(r['seed']),int(r['h'])) for r in rows]==[(s,h) for s in range(387000,387256) for h in (0,1,2,4,8)]
x = np.array([[float(F(r[k])) for k in ('raw','averaged','chosen','use_aug','maximum')] for r in rows]).reshape(256,5,5)
print('cut',rows[0]['cut'])
print(x.mean(0))
gain = x[:,:,0]-x[:,:,2]
for v in (gain.mean(1),gain[:,0]):
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,255)*sem(v))
