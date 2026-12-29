import numpy as np
import sys
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True)
assert len(a)==80
for k in ('selected','oracle'):
    for r in a[a[k]==1]:
        print(k,list(r)[:13],r['target']/r['factor'],r['target']*r['factor'])
for k in ('source','target'):
    print(k,'straddlers',sum((a[k]/a['factor']<=1e-6)&(a[k]*a['factor']>=1e-6)))
