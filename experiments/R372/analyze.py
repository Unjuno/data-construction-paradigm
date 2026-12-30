import csv
import sys
from collections import Counter
from pathlib import Path
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==147
with open(Path(__file__).resolve().parents[1]/'R370/priors.csv') as f:
    old = list(csv.DictReader(f))
for r in rows:
    if (r['a'],r['b'])==('4','8'):
        prior = [s for s in old if s['eighths']==r['eighths']]
        costs = [sum(int(s['loss'+str(i)]) for i in range(1,5)) for s in prior]
        assert int(r['minimum'])==min(int(s['symbols']) for s,c in zip(prior,costs) if c==0)
        assert int(r['binary'])==min(costs[:3])
    assert (int(r['minimum'])>2)==(int(r['binary'])>0)
print(Counter((r['groups'],r['minimum']) for r in rows))
print(max(rows,key=lambda r:int(r['binary'])))
print('three groups',next((r for r in rows if r['groups']=='3' and int(r['minimum'])>2),None))
