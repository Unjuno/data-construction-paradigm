import sys
import csv
from collections import Counter
from run import np,GRID,Path
from R06.analyze import ci
from scipy.stats import t

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['seed']),float(r['e'])):r for r in rows}
assert len(a)==len(rows)==224
with open(Path(__file__).parents[1]/'R54/lead.csv') as f:
    prior = {float(r['error']):float(r['risk']) for r in csv.DictReader(f) if r['policy']=='lead2'}
for e in GRID:
    g = [a[s,e] for s in range(5500,5532)]
    assert all(abs(float(r['lead2'])-prior[e])<1e-10 for r in g)
    print(e,Counter(r['choice'] for r in g),g[0]['perfect'],g[0]['oracle'])
    assert all(float(r['oracle_risk'])<=float(r['risk'])+1e-12 for r in g)
def means(k):
    return np.array([np.mean([float(a[s,e][k]) for e in GRID]) for s in range(5500,5532)])
d = means('lead2')-means('risk')
print('gain',d.mean(),t.interval(.95,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print('regret',np.mean(means('risk')-means('oracle_risk')))
print('seconds',sum(float(r['search_s']) for r in rows),rows[0]['setup_s'])
