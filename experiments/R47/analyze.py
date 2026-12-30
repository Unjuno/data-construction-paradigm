import csv
import sys
from pathlib import Path

with open(Path(__file__).parents[1]/'R46/windows.csv') as f:
    a = {r['method']:float(r['mse']) for r in csv.DictReader(f)}
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert [int(r['cents']) for r in rows]==list(range(301))
assert abs(float(rows[0]['mse'])-a['joint'])<1e-9
gain = [a['1']-float(r['mse']) for r in rows]
for j in range(1,len(rows)):
    for key in ('m','l'):
        assert int(rows[j][key])<=int(rows[j-1][key])
    if gain[j-1]*gain[j]<=0:
        print('crossing',j-1,j,gain[j-1],gain[j])
print('primary',gain[100],'residual',max(float(r['residual']) for r in rows))
