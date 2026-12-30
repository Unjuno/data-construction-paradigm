import csv
import sys
from statistics import mean
from pathlib import Path

with open(Path(__file__).parents[1]/'R73/matched.csv') as f:
    gates = {(int(r['L']),int(r['ratio']),int(r['threshold'])):r for r in csv.DictReader(f)}
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['L']),int(r['ratio']),int(r['depth'])):float(r['risk']) for r in rows}
assert len(a)==len(rows)
gains = []
for r in (1,2,3,4,6,8):
    for L in (8,20):
        for d,q in ((8,0),(32,9)):
            assert abs(a[L,r,d]-float(gates[L,r,q]['risk']))<1e-9
    d = min(range(33),key=lambda i:a[8,r,i])
    q = min(range(10),key=lambda i:float(gates[8,r,i]['risk']))
    gate = float(gates[20,r,q]['risk'])
    gains.append(a[20,r,d]-gate)
    print(r,d,q,a[20,r,d],gate,gains[-1],a[20,r,0])
print('primary',mean(gains))
for L in (8,20):
    print('seconds',L,sum(float(r['seconds']) for r in rows if int(r['L'])==L),
          sum(float(gates[L,r,0]['grid_s']) for r in (1,2,3,4,6,8)))
