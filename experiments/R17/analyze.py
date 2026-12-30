import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R06.analyze import np, ci

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==24*14
values = []
for seed in range(1700,1724):
    group = [r for r in rows if int(r['seed'])==seed]
    assert [int(r['index']) for r in group]==list(range(14))
    winner, = [r for r in group if r['chosen']=='1']
    assert winner==min(group[:12],key=lambda r:float(r['loss']))
    scores = np.array([float(r['score']) for r in group[:12]])
    values.append([scores.mean(),np.median(scores),float(winner['score']),
                   float(group[12]['score']),float(group[13]["score"]),float(winner["search_s"]),float(winner['audit_s'])])
avg,median,chosen,hand,spring,search,audit = np.array(values).T
print('primary',ci(hand-chosen),'median gain',ci(median-chosen))
print('means',avg.mean(),median.mean(),chosen.mean(),hand.mean(),spring.mean())
print('wins',*(int((chosen<a).sum()) for a in (avg,median,hand,spring)))
print('seconds',search.sum(),audit.sum(),'bad scenes',sum(int(r['bad_scenes']) for r in rows))
