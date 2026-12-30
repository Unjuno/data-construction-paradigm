import csv
import sys
from scipy.stats import t
from run import np,LAWS

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['seed']),r['law'],int(r['width'])):r for r in rows}
assert len(a)==len(rows)==128
for w in (128,512):
    def vals(k):
        return np.array([[float(a[s,l,w][k]) for l in LAWS] for s in range(6300,6332)])
    assert np.all(vals('n_learned')+vals('n_plugin')+vals('n_blend')==128*512)
    d = (vals('blend')-vals('selected')).mean(1)
    print(w,d.mean(),t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
    for k in ('learned','plugin','blend','selected'):
        print(k,vals(k).mean(),vals(k).mean(0))
print('seconds',vals('fit_s')[:,0].sum(),vals('reuse_s').sum())
