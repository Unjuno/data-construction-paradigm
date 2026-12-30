import sys
import csv
from scipy.stats import t
from run import np,PERIODS

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['seed']),int(r['period']),int(r['width']),int(r['start']),int(r['half'])):
     float(r['selected'])-float(r['blend']) for r in rows}
assert len(a)==len(rows)==1280
for p in PERIODS:
    for w in (128,512):
        diff = np.array([[[a[s,p,w,j,h] for h in range(2)] for j in range(2)]
                         for s in range(6400,6432)])
        d = diff.mean((1,2))
        print(p,w,d.mean(),*t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)),diff.mean((0,1)))
print('seconds',sum(float(r['decision_s']) for r in rows)/2)
