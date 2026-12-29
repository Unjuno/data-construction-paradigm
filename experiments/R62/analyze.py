from run import np,LAWS,GROUPS,sys,csv
from scipy.stats import t

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['group']),int(r['seed']),r['law']):r for r in rows}
assert len(a)==len(rows)==512
for m in GROUPS:
    for method in ('learned','plugin'):
        d = np.array([[float(a[m,s,l][method])-float(a[m,s,l]['selected']) for l in LAWS]
                      for s in range(6100,6132)]).mean(1)
        print(m,method,d.mean(),*t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
