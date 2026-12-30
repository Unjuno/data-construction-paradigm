import csv
import sys
from fractions import Fraction as F
from pathlib import Path
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
left,right = F(1),F(0)
for t in range(1,5):
    subset = [r for r in rows if int(r['threshold'])==t]
    hi = max(F(r['hi']) for r in subset if r['merge']=='8')
    lo = min(F(r['lo']) for r in subset if r['merge']=='4')
    left,right = min(left,hi),max(right,lo)
    print(t,hi,lo)
print('merge with 8 through',left,'merge with 4 from',right)
with open(Path(__file__).resolve().parents[1]/'R370/priors.csv') as f:
    for r in csv.DictReader(f):
        if r['symbols']=='2':
            p = F(int(r['eighths']),8)
            valid = p<=left if r['cuts']=='2' else p>=right
            assert valid==(sum(int(r['loss'+str(t)]) for t in range(1,5))==0)
