import csv
import sys

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['n']),int(r['block']),r['mode']):float(r['mse']) for r in rows}
assert len(a)==len(rows)==16
for n in (16,64,256,1024):
    print(n,{m:a[n,1,m]-a[n,2,m] for m in ('raw','four')})
print('max residual',max(float(r['residual']) for r in rows))
