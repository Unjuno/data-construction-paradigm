import csv
import sys
from fractions import Fraction as F
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
for name in ('nested','full'):
    a = [r for r in rows if r['code']==name]
    print(min(a,key=lambda r:F(r['boundary'])))
    for j in range(4,9):
        loss = sum(F(int(r['loss']),int(r['denominator'])) for r in a if int(r['j'])==j)
        print(j,loss,float(loss))
