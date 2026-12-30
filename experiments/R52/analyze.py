import csv
import sys

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==5
for r in rows:
    fixed = [float(r[f'fixed{i}']) for i in range(9)]
    print(r['L'],fixed.index(min(fixed)),min(fixed)-float(r['adaptive']),r['probes'],r['residual'])
