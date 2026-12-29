import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R06.analyze import np,ci

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(r['labels'],r['method'],int(r['seed'])):float(r['mean']) for r in rows}
assert len(a)==len(rows)==480
for k in ('one','repeat','exact'):
    values = {m:np.array([a[k,m,i] for i in range(4200,4232)])
              for m in ('full','coarse','learned','random','global_mean')}
    print(k,{m:round(float(v.mean()),6) for m,v in values.items()},
          'gain',ci(values['coarse']-values['learned']))
print('selection seconds',sum(float(r['selection_s']) for r in rows)/15)
