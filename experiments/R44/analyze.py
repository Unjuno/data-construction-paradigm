import csv
import sys
from pathlib import Path

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['d']),int(r['r'])):float(r['risk']) for r in rows}
assert len(a)==len(rows)==896
with open(Path(__file__).parents[1]/'R43/allocation.csv') as f:
    for r in csv.DictReader(f):
        if r['method']=='full':
            assert abs(float(r['expected'])-a[1,int(r['repeats'])])<1e-10
for d in (1,2,4,8,16,32,64):
    ranked = sorted([r for r in rows if int(r['d'])==d],key=lambda r:float(r['risk']))
    b = ranked[0]
    print(d,*[b[k] for k in ('sensor','r','worlds','intrinsic','risk')],
          'gap',float(ranked[1]['risk'])-float(b['risk']))
print('max residual',max(float(r['residual']) for r in rows))
print('MC z',[(float(r['mc'])-float(r['risk']))/float(r['se']) for r in rows if r['mc']])
