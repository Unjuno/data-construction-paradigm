from pathlib import Path
import csv
import sys

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
with open(Path(__file__).parents[1]/'R32/sweep.csv') as f:
    ref = {(int(r['percent']),r['code']):float(r['mse']) for r in csv.DictReader(f)}
for field in ('mse','known'):
    a = {(int(r['source']),int(r['target']),r['code']):float(r[field]) for r in rows}
    assert len(a)==len(rows)==16
    if field=='mse':
        for (s,d,k),v in a.items():
            if s==d:
                assert abs(ref[s,k]-v)<1e-12
    x,t,s,b = [a[i,j,'total']-a[i,j,'both'] for i in (0,10) for j in (0,10)]
    print(field,x,t,s,b,'source',x-s,t-b,'target',x-t,s-b,'interaction',b-s-t+x)
    print('averages',(x-s+t-b)/2,(x-t+s-b)/2,'difference',t-s)
