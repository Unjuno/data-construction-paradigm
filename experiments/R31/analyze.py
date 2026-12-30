import sys
import csv
from pathlib import Path

with open(Path(__file__).parents[1]/'R30/phases.csv') as f:
    ref = {(r['n'],r['b']):float(r['mse']) for r in csv.DictReader(f) if r['design']=='shift'}
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==80
for n,b in ref:
    g = {r['code']:r for r in rows if r['n']==n and r['b']==b}
    for field,sign in [('mse',1),('known',1),('law_mi',-1)]:
        a = {k:sign*float(r[field]) for k,r in g.items()}
        for x,y in [('full','ordered'),('ordered','augmented'),('augmented','total'),('augmented','both')]:
            assert a[x]<=a[y]+1e-12
    e = {k:float(r['mse']) for k,r in g.items()}
    assert abs(e['full']-ref[n,b])<1e-12
    if n=='1024':
        gap = e['total']-e['full']
        print(n,b,gap,(e['total']-e['augmented'])/gap)
print('max residual',max(float(r['residual']) for r in rows))
