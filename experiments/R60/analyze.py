import csv
import sys
from scipy.stats import t
from run import np

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==224
for key,sign,oracle in [('persistent',1,'integrated'),('redraw',-1,'mean')]:
    a = {(int(r['seed']),r['model']):float(r[key]) for r in rows}
    assert len(a)==224
    def values(m):
        return np.array([a[i,m] for i in range(6000,6032)])
    d = sign*(values('plugin')-values('learned'))
    assert min(a.values())>=values(oracle)[0]-1e-12
    print(key,values('learned').mean(),values('plugin').mean(),d.mean(),
          t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print('seconds',sum(float(r['train_s']) for r in rows)/7)
