import csv
import sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R06.analyze import ci,np

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==32*36
values = []
for seed in range(2300,2332):
    g = [r for r in rows if int(r['seed'])==seed]
    assert len(g)==36
    winners = []
    for field,flag in [('paired','win'),('shuffled','control')]:
        w, = [r for r in g if r[flag]=='1']
        assert w==max(g,key=lambda r:float(r[field]))
        winners.append(float(w['risk']))
    values.append(winners+[float(g[0]['generation_s']),float(g[0]['search_s'])])
p,s,gen,cost = np.array(values).T
print('primary',ci(s-p),'means',p.mean(),s.mean(),'wins',(p<s).sum())
print('seconds',gen.sum(),cost.sum())
print(Counter((r['r'],r['a']) for r in rows if r['win']=='1'))
for key in [('1','0'),('0.75','0.2'),('0.375','0')]:
    print(key,next(r['risk'] for r in rows if (r['r'],r['a'])==key))
