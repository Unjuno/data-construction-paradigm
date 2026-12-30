from run import sys,csv,np,HAZARDS
from scipy.stats import t

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(float(r['hazard']),r['method'],int(r['seed'])):float(r['risk']) for r in rows}
assert len(a)==len(rows)==768
for h in HAZARDS:
    def vals(m):
        return np.array([a[h,m,s] for s in range(6500,6532)])
    for m in ('soft','threshold','rolling'):
        d = vals('blend')-vals(m)
        print(h,m,d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print('seconds',sum(float(r['train_s']) for r in rows)/24,sum(float(r['filter_s']) for r in rows)/6)
