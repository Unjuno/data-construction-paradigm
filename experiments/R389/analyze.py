import csv
import sys
import numpy as np
from collections import Counter
from fractions import Fraction as F
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==768
for law in range(3):
    data = [r for r in rows if int(r['law'])==law]
    x = np.array([[float(F(r[k])) for k in ('raw','all','chosen','oracle')] for r in data])
    v = x[:,int(law==0)]-x[:,2]
    print(law,Counter(r['step'] for r in data),x.mean(0),v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,255)*sem(v))
