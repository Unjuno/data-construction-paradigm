import csv
import sys
from pathlib import Path
from run import observations,np

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
g = {(int(r['percent']),r['code']):r for r in rows}
assert len(rows)==len(g)==404
with open(Path(__file__).parents[1]/'R31/codes.csv') as f:
    for r in csv.DictReader(f):
        if (r['n'],r['b'])==('1024','2') and r['code']!='ordered':
            assert abs(float(r['mse'])-float(g[0,r['code']]['mse']))<1e-12
for r in rows:
    assert float(r['mse'])<=float(r['frozen'])+1e-12
m,t = observations(1)
np.testing.assert_allclose(m[:,:8],m[:,8:],atol=1e-12)
np.testing.assert_allclose(t[:8],t[8:],atol=1e-12)
for name in ('mse','frozen'):
    d = np.array([float(g[i,'total'][name])-float(g[i,'both'][name]) for i in range(101)])
    print(name,'10%',d[10],'sign changes after',np.flatnonzero(d[:-1]*d[1:]<0))
print('max residual',max(float(r['residual']) for r in rows))
