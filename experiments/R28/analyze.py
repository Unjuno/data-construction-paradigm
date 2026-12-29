import csv
import sys

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(r['n'],r['kind']):float(r['mse']) for r in rows}
assert len(a)==len(rows)==27
for n in [str(4**j) for j in range(3,11)]+['limit']:
    f,r,p = [a[n,k] for k in ('fixed','root','prop')]
    print(n,f,r,p,min(f,p)-r)
for field in ('residual','difference'):
    print(field,max(float(r[field]) for r in rows))
