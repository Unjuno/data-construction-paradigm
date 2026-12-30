import sys
import csv
from fractions import Fraction as F
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==877
valid = [r for r in rows if all(r['loss'+k]=='0' for k in '134')]
for m in (5,6):
    ranked = sorted((r for r in valid if int(r['size'])<=m),key=lambda r:F(r['brier']))
    assert F(ranked[0]['brier'])<F(ranked[1]['brier'])
    print(m,ranked[0])
print('refinement',next(r for r in valid if r['code']=='1.2.12.16.32.64'))
