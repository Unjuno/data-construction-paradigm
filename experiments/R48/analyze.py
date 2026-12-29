from pathlib import Path
import csv
import sys

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
with open(Path(__file__).parents[1]/'R46/windows.csv') as f:
    ref = {'endpoint':next(float(r['mse']) for r in csv.DictReader(f) if r['method']=='1')}
with open(Path(__file__).parents[1]/'R47/prices.csv') as f:
    ref['joint'] = next(float(r['mse']) for r in csv.DictReader(f) if r['cents']=='100')
best = {}
for key in ref:
    g = [r for r in rows if r['sensor']==key]
    assert list(range(1025))==[int(r['budget']) for r in g]
    assert all(int(r['cost'])<=1024 for r in g)
    assert abs(float(g[512]['mse'])-ref[key])<1e-9
    best[key] = min(float(r['mse']) for r in g)
    print(key,'seconds',sum(float(r['seconds']) for r in g))
    for field,op in [('mse',min),('law_bits',max)]:
        optimum = op(float(r[field]) for r in g)
        print(field,[(r['budget'],r['m'],r['l'],r['mse'],r['law_bits']) for r in g
                     if abs(float(r[field])-optimum)<1e-12])
print('primary',best['endpoint']-best['joint'],'max residual',max(float(r['residual']) for r in rows))
