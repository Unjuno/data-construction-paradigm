import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R06.analyze import np,ci

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['seed']),int(r['n']),r['pairing']):r for r in rows}
assert len(a)==len(rows)==128
for n in (256,4096):
    results = []
    for mode in ('shared','independent'):
        g = [a[s,n,mode] for s in range(3600,3632)]
        results.append(np.array([float(r['mse']) for r in g]))
        print(n,mode,results[-1].mean(),'oracle',sum(r['mask']=='61120' for r in g))
    print('gain',ci(results[0]-results[1]))
print('seconds',sum(float(r['search_s']) for r in rows),
      sum(float(a[s,4096,'shared']['generation_s']) for s in range(3600,3632)))
