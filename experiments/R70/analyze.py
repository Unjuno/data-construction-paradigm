import csv
import sys
from pathlib import Path
root = Path(__file__).parents[1]
with open(sys.argv[1]) as f:
    a = {int(r['depth']):r for r in csv.DictReader(f)}
assert sorted(a)==list(range(33))
with open(root/'R68/depth.csv') as f:
    for r in csv.DictReader(f):
        for k in ('drift','known','unknown'):
            assert abs(float(a[int(r['depth'])][k])-float(r[k]))<1e-9
with open(root/'R69/gates.csv') as f:
    gate = next(r for r in csv.DictReader(f) if r['threshold']=='3')
for k in ('known','unknown'):
    best = min(a,key=lambda d:float(a[d][k]))
    print(k,best,a[best],float(a[best][k])-float(gate['risk']))
print('seconds',sum(float(r['seconds']) for r in a.values()))
