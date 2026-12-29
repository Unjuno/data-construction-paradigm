import sys
import csv
from run import np,REPEATS,BUDGET,SENSOR
from R06.analyze import ci

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['repeats']),r['method'],int(r['seed'])):r for r in rows}
assert len(rows)==len(a)==32*8*3
def vals(r,k,field='mean'):
    return np.array([float(a[r,k,s][field]) for s in range(4300,4332)])

checks = []
for r in REPEATS:
    row = a[r,'coarse',4300]
    assert int(row['cost'])<=BUDGET<int(row['cost'])+SENSOR+1024*r
    print(r,row['worlds'],row['cost'],np.round([vals(r,k).mean() for k in ('coarse','learned','full')],6))
    for k in ('coarse','full'):
        delta = vals(r,k)-vals(r,k,'expected')
        checks.append(abs(delta.sum())/np.linalg.norm(vals(r,k,'sd')/16))
print('primary',ci(vals(1,'coarse')-vals(16,'learned')))
print('max abs MC z',max(checks),'seconds',vals(1,'full','selection_s').sum())
