import csv
import sys

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['n']),int(r['b']),r['mode']):float(r['hidden']) for r in rows}
assert len(a)==len(rows)==48
for n in (16,64,256,1024):
    print(n,{m:a[n,2,m]-a[n,4,m] for m in ('raw','four')})
print('max residual',max(float(r['residual']) for r in rows))
