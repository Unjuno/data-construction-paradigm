import sys
import csv
from scipy.stats import t
from run import np,LAWS

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['seed']),r['law'],int(r['n'])):r for r in rows}
assert len(rows)==len(a)==192
for n in (8,32,128):
    def vals(key):
        return np.array([[float(a[s,l,n][key]) for l in LAWS] for s in range(6100,6132)])
    freq = vals('learned_count')/128
    x,y,z = map(vals,('learned','plugin','selected'))
    np.testing.assert_allclose(z,freq*x+(1-freq)*y,rtol=0,atol=1e-15)
    print(n,'selection',freq.mean(0),'risks',x.mean(),y.mean(),z.mean())
    for v in (x,y):
        d = (v-z).mean(1)
        print('gain',d.mean(),t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print('seconds',vals('train_s')[:,0].sum(),vals('adapt_s').sum())
