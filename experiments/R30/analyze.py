import csv
import sys

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['n']),int(r['b']),r['design']):float(r['mse']) for r in rows}
assert len(a)==len(rows)==64
for b in (2,4,8,16):
    print(b,*[a[1024,b,k] for k in ('original','same','shift','pooled')])
print('primary',a[1024,2,'original']-a[1024,2,'shift'])
print('max residual',max(float(r['residual']) for r in rows))
