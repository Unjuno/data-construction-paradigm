import sys
import csv

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['depth']),r['summary']):float(r['mechanism']) for r in rows}
assert len(a)==len(rows)==25
for n in (2,4,8,16,32):
    assert abs(a[n,'lead']-a[n,'absolute'])<1e-12
    assert abs(a[n,'count'])<1e-12
    assert a[n,'joint']>=a[n,'lead']-1e-12
print('primary',a[8,'joint']-2*a[8,'lead'],'residual',max(float(r['residual']) for r in rows))
