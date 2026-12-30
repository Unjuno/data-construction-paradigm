import csv
import sys
from pathlib import Path
root = Path(__file__).parents[1]
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['L']),int(r['threshold'])):float(r['risk']) for r in rows}
assert len(a)==len(rows)==40
q = min(range(10),key=lambda j:a[4,j])
assert all(int(r['selected'])==(int(r['threshold'])==q) for r in rows)
with open(root/'R69/gates.csv') as f:
    for r in csv.DictReader(f):
        assert abs(a[32,int(r['threshold'])]-float(r['risk']))<1e-9
with open(root/'R70/static.csv') as f:
    print('gain',min(float(r['unknown']) for r in csv.DictReader(f))-a[32,q])
for L in (4,8,16,32):
    best = min(range(10),key=lambda j:a[L,j])
    print(L,q,best,a[L,q],a[L,q]-a[L,best])
