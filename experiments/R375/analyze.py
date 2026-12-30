import csv
import sys
from fractions import Fraction as F
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
for k in ('canonical','chosen','reverse','random'):
    gaps = [F(r[k])-F(r['best']) for r in rows]
    print(k,sum(g>0 for g in gaps),sum(gaps),float(sum(gaps)/77309411328/len(rows)))
for r in rows:
    if r['chosen']!=r['best']:
        print(r)
