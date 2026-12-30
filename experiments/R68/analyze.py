import csv
import sys
from pathlib import Path
from statistics import mean

with open(sys.argv[1]) as f:
    a = {int(r['depth']):{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)}
with open(Path(__file__).parents[1]/'R58/joint.csv') as f:
    old = mean(float(r['mse']) for r in csv.DictReader(f) if r['policy']=='fixed8' and r['decoder']=='integrated')
assert abs(old-a[8]['drift']-a[8]['persistent_order'])<1e-9
with open(Path(__file__).parents[1]/'R67/info.csv') as f:
    for r in csv.DictReader(f):
        if r['summary']=='joint':
            assert abs(a[int(r['depth'])]['mechanism_bits']-float(r['mechanism']))<1e-12
assert all(r['unknown']>=r['known']-1e-12 for r in a.values())
print('gain',a[8]['known']-a[32]['known'])
