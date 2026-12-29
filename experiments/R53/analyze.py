import csv
import sys
from pathlib import Path

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==101
with open(Path(__file__).parents[1]/'R52/policy.csv') as f:
    ref = next(r for r in csv.DictReader(f) if r['L']=='32')
for k,j in [('adaptive','adaptive'),('fixed','fixed7'),('zero','fixed0')]:
    assert abs(float(rows[0][k])-float(ref[j]))<1e-9
for x,y in [('adaptive','fixed'),('adaptive','zero'),('fixed','zero')]:
    d = [float(r[x])-float(r[y]) for r in rows]
    print(x,y,'at 5%',d[10],'crossings',[(i/200,(i+1)/200) for i in range(100) if d[i]*d[i+1]<=0])
