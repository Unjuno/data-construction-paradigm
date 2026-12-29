import sys
import csv
import numpy as np
from scipy.stats import t

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==98
base = float(rows[-2]['target'])
for arm in ('aligned','permuted','deleted'):
    block = [r for r in rows if r['arm']==arm]
    assert [int(r['seed']) for r in block]==list(range(8300,8332))
    d = np.array([float(r['target'])-base for r in block])
    print(arm,d.mean(),t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)) if d.std() else 'tie',sum(d==0))
for r in rows[-2:]:
    print(r)
for k,n in [('shared_s',3),('permute_s',3),('fit_s',1),('audit_s',1)]:
    print(k,sum(float(r[k]) for r in rows)/n)
