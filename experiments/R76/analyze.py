import sys
import csv
from scipy.stats import t
import numpy as np

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['seed']),int(r['ratio']),r['family'],int(r['n'])):r for r in rows}
assert len(a)==len(rows)==768
for n in (256,4096):
    def vals(f,k):
        return np.array([[float(a[s,r,f,n][k]) for r in (1,2,3,4,6,8)] for s in range(7600,7632)])
    delta = vals('fixed','target')-vals('mixed','target')
    d = delta.mean(1)
    print(n,d.mean(),t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)),delta.mean(0))
    for family in ('fixed','mixed'):
        print(family,vals(family,'match').mean(),vals(family,'target').mean())
        if n==4096:
            x = vals(family,'avg_empirical')-vals(family,'avg_exact')
            print('mean family risk deviations in SE',x.mean(0)*np.sqrt(32)/x.std(0,ddof=1))
print('times',vals('fixed','generation_s').sum(),sum(vals(f,'stack_s').sum() for f in ('fixed','mixed')))
