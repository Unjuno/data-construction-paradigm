import csv
import sys
from pathlib import Path

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(float(r['e']),r['pairing']):r for r in rows}
assert len(a)==len(rows)==8
with open(Path(__file__).parents[1]/'R34/masks.csv') as f:
    for r in csv.DictReader(f):
        if r['method']=='selected':
            e = float(r['e'])
            x,y = a[e,'shared'],a[e,'independent']
            assert x['mask']==r['mask'] and abs(float(x['mse'])-float(r['risk']))<1e-12
            print(e,float(x['mse'])-float(y['mse']))
