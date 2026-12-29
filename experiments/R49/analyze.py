import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R06.analyze import ci,np

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['L']),r['method'],int(r['seed'])):float(r['error']) for r in rows}
assert len(a)==len(rows)==640
for L in (4,8,16,32):
    v = {m:np.array([a[L,m,s] for s in range(4900,4932)]) for m in
         ('all','endpoint','first','direction','zero_drift')}
    np.testing.assert_array_equal(v['all'],v['endpoint'])
    print(L,{k:round(float(x.mean()),6) for k,x in v.items()},ci(v['first']-v['endpoint']))
