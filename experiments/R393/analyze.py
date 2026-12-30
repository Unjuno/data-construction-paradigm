import csv
import sys
from fractions import Fraction as F
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
for h in range(18):
    for name in ('nested','full'):
        a = [r for r in rows if int(r['h'])==h and r['code']==name]
        loss = [sum((F(r['best'])-F(r[k]))/int(r['denominator']) for r in a)
                for k in ('lex','averaged','phase')]
        print(h,name,loss[0],*[round(float(v),6) for v in loss])
