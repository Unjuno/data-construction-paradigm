import sys
import csv
from pathlib import Path

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(float(r['error']),r['policy']):float(r['risk']) for r in rows}
assert len(rows)==len(a)==77
with open(Path(__file__).parents[1]/'R53/noise.csv') as f:
    ref = {float(r['error']):r for r in csv.DictReader(f)}
for e in sorted({k[0] for k in a}):
    for name,key in [('fixed7','fixed'),('lead1','adaptive'),('fixed0','zero')]:
        assert abs(a[e,name]-float(ref[e][key]))<1e-9
    fixed = [a[e,f'fixed{j}'] for j in range(9)]
    print(e,fixed.index(min(fixed)),min(fixed)-a[e,'lead2'])
print('max residual',max(float(r['residual']) for r in rows))
