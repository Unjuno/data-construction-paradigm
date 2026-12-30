import csv
import sys
from fractions import Fraction as F
import numpy as np
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
for d,n in [(7,256),(8,512)]:
    a = [r for r in rows if int(r['distance'])==d]
    assert [(int(r['j']),int(r['cutoff'])) for r in a]==[(j,k) for _ in range(n) for j in range(4,9) for k in (0,4,8,16,32)]
    g = np.array([float(F(r['gain'])) for r in a]).reshape(n,5,5)
    u = np.array([int(r['use']) for r in a]).reshape(n,5,5)
    print(d,g.mean((0,1)),u.mean((0,1)),(g>0).sum((0,1)),(g<0).sum((0,1)))
    v = (-g[:,:,2] if d==7 else g[:,:,2]-g[:,:,0]/2).mean(1)
    print(v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,n-1)*sem(v))
