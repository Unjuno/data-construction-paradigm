import csv
import sys
from scipy.stats import t
import numpy as np

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(r['target'],r['method'],int(r['seed'])):float(r['mean']) for r in rows}
assert len(a)==len(rows)==320
for name in ('terminal','original'):
    for method in ('learned','full','coarse','random','global_mean'):
        v = np.array([a[name,method,i] for i in range(4100,4132)])
        if method=='learned':
            baseline = v
            print(name,method,v.mean())
        else:
            d = v-baseline
            print(name,method,v.mean(),d.mean(),t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print('selection seconds',sum(float(r['selection_s']) for r in rows)/10)
