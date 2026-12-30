import csv
import sys

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==148
for n in (16,64,256,1024):
    group = [r for r in rows if int(r['n'])==n]
    roles = {k:r for r in group for k in r['role'].split()}
    print(n,[(k,r['r'],r['a'],round(float(r['mse']),8)) for k,r in roles.items()])
print('primary',float(roles['clip']['mse'])-float(roles['mi']['mse']))
print('residual',max(float(r['residual']) for r in rows),'search_s',rows[0]['search_s'])
