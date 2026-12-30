import csv
import sys

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['n']),int(r['b']),r['mode']):float(r['risk']) for r in rows}
assert len(a)==len(rows)==24
for n in (16,64,256,1024):
    print(n, {m:a[n,n//2,m]-a[n,1,m] for m in ('raw','quantile','clip')})
print('max residual',max(float(r['residual']) for r in rows))
