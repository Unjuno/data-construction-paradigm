import csv
import sys
from pathlib import Path

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {r['method']:float(r['mse']) for r in rows}
assert len(rows)==len(a)==5
with open(Path(__file__).parents[1]/'R45/retention.csv') as f:
    for r in csv.DictReader(f):
        if r['retention'] in a:
            assert abs(a[r['retention']]-float(r['risk']))<1e-9
print('gain',a['raw']-a['joint'],'residual',max(float(r['residual']) for r in rows))
