import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R06.analyze import np, ci

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==32*28
values = []
for seed in range(1800,1832):
    block = []
    for law in ('simulate','decay'):
        g = [r for r in rows if r['law']==law and int(r['seed'])==seed]
        assert [int(r['index']) for r in g]==list(range(14))
        pool = [(r['kind'],r['scale']) for r in g[:12]]
        if block:
            assert pool==first
        first = pool
        chosen, = [r for r in g if r['chosen']=='1']
        assert chosen==min(g[:12],key=lambda r:float(r['loss']))
        block.append([float(g[12]['score'])-float(chosen['score']),
                      float(chosen['search_s']),float(chosen['audit_s'])])
    values.append(block)
a = np.array(values)
s,d = a[:,:,0].T
print('interaction',ci(d-s),'saturating',ci(s),'decaying',ci(d))
print('reversals',((s<0)&(d>0)).sum(),'seconds',a[:,:,1:].sum((0,1)))
