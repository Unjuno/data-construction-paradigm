import csv
import sys
import numpy as np
from fractions import Fraction as F
from scipy.stats import t,sem
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
for n in (128,8192):
    group = [r for r in rows if int(r['n'])==n]
    assert [int(r['seed']) for r in group]==list(range(380000,380512))
    for k in ('expected','loss'):
        a = np.array([[float(F(r[k+j])) for j in '56'] for r in group])/77309411328
        v = a[:,1]-a[:,0]
        print(n,k,a.mean(0),v.mean(),v.mean()+np.array([-1,1])*t.ppf(.9875,511)*sem(v))
    print('ties',[sum(int(r['ties'+j])>1 for r in group) for j in '56'])
