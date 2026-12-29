import sys
import csv
import numpy as np
from scipy.stats import t

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['seed']),int(r['ratio']),r['family'],r['label']):r for r in rows}
assert len(a)==len(rows)==768
def vals(name,key,k='risk'):
    return np.array([[float(a[s,r,name,key][k]) for r in (1,2,3,4,6,8)] for s in range(7700,7732)])
for key in ('binary','exact'):
    diff = vals('fixed',key)-vals('mixed',key)
    d = diff.mean(1)
    print(key,d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)),diff.mean(0))
for name in ('fixed','mixed'):
    print(name,'binary cost',np.mean(vals(name,'binary')-vals(name,'exact')))
for key,repeat in [('source_s',4),('path_s',4),('search_s',2),('audit_s',1)]:
    print(key,sum(float(r[key]) for r in rows)/repeat)
