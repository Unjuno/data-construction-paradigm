from fractions import Fraction as F
import sys
import csv
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
for name in ('nested','full'):
    group = [r for r in rows if r['code']==name and int(r['candidates'])]
    print(name,min(group,key=lambda r:F(r['onset'])))
