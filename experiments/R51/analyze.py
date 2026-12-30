import csv
import sys
from run import SIZES,PROBES

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['L']),int(r['probes'])):float(r['risk']) for r in rows}
assert len(a)==len(rows)==35
for L in SIZES:
    best = min(PROBES,key=lambda r:a[L,r])
    print(L,'gain',a[L,0]-a[L,1],'best',best,a[L,best])
print('max residual',max(float(r['residual']) for r in rows))
