import csv
import sys
from pathlib import Path

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
with open(Path(__file__).parents[1]/'R28/growth.csv') as f:
    ref = {(int(r['n']),int(r['b'])):float(r['mse']) for r in csv.DictReader(f)
           if r['n']!='limit'}
a = {(int(r['n']),int(r['b']),int(r['parity']),int(r['offset'])):float(r['mse']) for r in rows}
assert len(a)==len(rows)==48
errors = [float(r['residual']) for r in rows]
for j in range(5,11):
    n = 4**j
    root,prop = 2**j,n//8
    for b in (root,prop):
        errors.append(abs(a[n,b,1,1]-ref[n,b]))
    base,o,i,total = [a[n,root,u,v]-a[n,prop,u,v] for u in (0,1) for v in (0,1)]
    interaction = total-i-o+base
    iid = (i-base+total-o)/2
    offset = (o-base+total-i)/2
    errors.extend([abs(base),abs(total-iid-offset-base)])
    print(n,'iid',iid,'offset',offset,'interaction',interaction,
          'iid then offset',i-base,total-i,'offset then iid',o-base,total-o)
print('max error',max(errors))
