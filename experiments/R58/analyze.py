import csv
import sys
from run import Path,np

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==72
with open(Path(__file__).parents[1]/'R57/common.csv') as f:
    ref = next(csv.DictReader(f))
for policy in ('fixed8','lead2','fixed0'):
    g = [r for r in rows if r['policy']==policy]
    m = {k:np.mean([float(r['mse']) for r in g if r['decoder']==k])
         for k in ('integrated','low','mean','lead_only')}
    assert min(m.values())>=m['integrated']-1e-12
    if policy=='fixed0':
        assert abs(m['integrated']-float(ref['no_probe']))<1e-12
    print(policy,m,'oracle',np.mean([float(r['oracle']) for r in g]),'gain',m['low']-m['integrated'])
