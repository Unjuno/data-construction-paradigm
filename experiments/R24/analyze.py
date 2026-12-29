import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R06.analyze import np, ci

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==96
scores = []
for s in range(2400,2432):
    g = {r['mode']:r for r in rows if int(r['seed'])==s}
    p = g['paired']
    scores.append([float(g[k]['risk']) for k in ('paired','shuffled','constant')]+
                  [float(p[k]) for k in ('oracle','search_s','train_s')])
p,s,c,o,search,total = np.array(scores).T
print('means',p.mean(),s.mean(),c.mean(),o.mean())
print('primary',ci(s-p),'gap',ci(p-o),'seconds',search.sum(),total.sum())
