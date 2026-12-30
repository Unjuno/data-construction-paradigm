from run import sys,csv,TEST,np
from scipy.stats import t

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['seed']),float(r['hazard'])):r for r in rows}
assert len(rows)==len(a)==128
def vals(k):
    return np.array([[float(a[s,h][k]) for h in TEST] for s in range(6600,6632)])
for key in ('fixed','static','blend','supplied'):
    delta = vals(key)-vals('mix')
    d = delta.mean(1)
    print(key,d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)),delta.mean(0))
print('posterior',np.stack([vals(k).mean(0) for k in ('p0','p128','p16','p2')],1))
print('seconds',vals('train_s')[:,0].sum(),vals('filter_s').sum())
