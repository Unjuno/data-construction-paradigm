import csv
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R06.analyze import ci,np

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==128
a = []
for seed in range(2700,2732):
    g = [r for r in rows if int(r['seed'])==seed]
    assert [int(r['b']) for r in g]==[2,4,8,16]
    values = []
    for flag,score in [('win','paired'),('control','shuffled')]:
        w, = [r for r in g if r[flag]=='1']
        assert w==max(g,key=lambda r:float(r[score]))
        values.extend(float(w[k]) for k in ('scaled','fixed'))
    a.append(values+[float(g[0][k]) for k in ('generation_s','search_s')])
p,f,s,h,gen,cost = np.array(a).T
print('primary',ci(s-p),'means',p.mean(),f.mean(),s.mean(),h.mean())
for flag in ('win','control'):
    print(flag,Counter(r['b'] for r in rows if r[flag]=='1'))
for field in ('scaled','fixed'):
    v = [float(r[field]) for r in g]
    print(field,v,np.mean(v))
print('seconds',gen.sum(),cost.sum())
