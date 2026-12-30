import csv
import sys
import numpy as np
from collections import Counter
from fractions import Fraction as F
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==2304
for h in range(3):
    for n in (128,512,2048):
        group = [r for r in rows if int(r['h'])==h and int(r['n'])==n]
        assert [int(r['seed']) for r in group]==list(range(390000,390256))
        keys = ['raw','all','chosen']+(['gate'] if n==512 else [])
        x = np.array([[float(F(r[k])) for k in keys] for r in group])
        v = x[:,2]-x[:,0]
        print(h,n,Counter(r['step'] for r in group),x.mean(0),v.mean(),v.mean()+np.array([-1,1])*t.ppf(.975,255)*sem(v))
