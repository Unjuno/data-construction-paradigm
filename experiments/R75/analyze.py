import csv
import sys
from pathlib import Path
from statistics import mean

root = Path(__file__).parents[1]
with open(root/'R74/static.csv') as f:
    fixed = {(int(r['ratio']),int(r['depth'])):float(r['risk']) for r in csv.DictReader(f) if r['L']=='8'}
with open(root/'R73/matched.csv') as f:
    gates = {(int(r['ratio']),int(r['threshold'])):float(r['risk']) for r in csv.DictReader(f) if r['L']=='8'}
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {}
times = {}
for r in rows:
    L,j,d,b,q = [int(r[k]) for k in ('L','ratio','early','late','threshold')]
    if L==8 and d==b:
        assert abs(float(r['risk'])-fixed[j,d])<1e-9
    if L==8 and (d,b)==(8,32):
        assert abs(float(r['risk'])-gates[j,q])<1e-9
    key = L,j,r['family']
    times[key] = float(r['incremental_s'])
    if r['selected']=='1':
        assert key not in a
        a[key] = ((d,b,q),float(r['risk']))
assert len(a)==48
for (L,j,k),(opt,x) in a.items():
    assert a[8,j,k][0]==opt
for k in ('fixed','mixed','sparse','zero'):
    print(k,sum(t for (L,j,name),t in times.items() if name==k and L==8))
gains = []
for j in (1,2,3,4,6,8):
    f,m,s = [a[18,j,k] for k in ('fixed','mixed','sparse')]
    gains.append(f[1]-m[1])
    print(j,f,m,s[1]-m[1])
print('primary',mean(gains))
