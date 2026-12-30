import csv
import sys
from run import SIZES,np

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
checks = [abs(float(r['simulation'])-float(r['risk']))/float(r['se']) for r in rows if r['se']]
assert len(checks)==8
print('max MC deviation in SE',max(checks))
for t in ('terminal','original'):
    for n in SIZES:
        line = []
        for name in ('full','independent','shared'):
            g = [r for r in rows if r['target']==t and int(r['n'])==n and r['method']==name]
            assert sum(int(r['count']) for r in g)==32
            line.append(sum(int(r['count'])*float(r['risk']) for r in g)/32)
        print(t,n,np.round(line,6))
