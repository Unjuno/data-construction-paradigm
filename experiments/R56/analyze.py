import csv
import sys
from scipy.stats import t
from run import GRID,np

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['seed']),float(r['e'])):r for r in rows}
assert len(a)==len(rows)==224
def values(key):
    return np.array([[float(a[s,e][key]) for e in GRID] for s in range(5600,5632)])

for prefix in ('','true_'):
    d = values(prefix+'lead2')-values(prefix+'selected')
    v = d.mean(1)
    print(prefix,'gain',v.mean(),t.interval(.95,31,loc=v.mean(),scale=v.std(ddof=1)/np.sqrt(32)))
    print(GRID,d.mean(0))
print('excess',(values('selected')-values('true_selected')).mean(0))
print('seconds',values('search_s').sum())
