import csv
import sys
from pathlib import Path

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(float(r['e']),r['method']):float(r['risk']) for r in rows}
assert len(a)==len(rows)==16
with open(Path(__file__).parents[1]/'R32/sweep.csv') as f:
    for r in csv.DictReader(f):
        e = int(r['percent'])/100
        if r['code']=='both' and (e,'flag') in a:
            assert abs(a[e,'flag']-float(r['mse']))<1e-12
for e in (0,.1,.5,1):
    print(e,'flag gain',a[e,'flag']-a[e,'selected'],'oracle gap',a[e,'selected']-a[e,'oracle'])
print('seconds',sum(float(r['search_s']) for r in rows if r['method']=='selected'))
