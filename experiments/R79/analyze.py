import sys
import csv
import numpy as np
from scipy.stats import t

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['seed']),int(r['ratio']),r['family'],r['label']):r for r in rows}
assert len(a)==len(rows)==2304
def vals(name,key,k='target'):
    return np.array([[float(a[s,r,name,key][k]) for r in (1,2,3,4,6,8)] for s in range(7900,7964)])
for key in ('binary','conditional','empirical'):
    diff = vals('fixed',key)-vals('mixed',key)
    d = diff.mean(1)
    print(key,d.mean(),*t.interval(.95,63,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(64)),diff.mean(0))
for name in ('fixed','mixed'):
    print(name,'binary cost',np.mean(vals(name,'binary')-vals(name,'conditional')))
for key,repeat in [('source_s',6),('path_s',6),('fit_s',1),('audit_s',1)]:
    print(key,sum(float(r[key]) for r in rows)/repeat)
for key in ('binary','conditional','empirical'):
    print(key,'label error',vals('mixed',key,'label_error').mean())
d = (vals('mixed','binary')-vals('mixed','empirical')).mean(1)
print('primary',d.mean(),*t.interval(.95,63,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(64)))
print('setup',rows[0]['setup_s'])
print('missing',vals('mixed','empirical','missing').mean())
print('crossfit_s',vals('mixed','empirical','crossfit_s').sum())
print('empirical penalty',np.mean(vals('mixed','empirical')-vals('mixed','conditional')))
