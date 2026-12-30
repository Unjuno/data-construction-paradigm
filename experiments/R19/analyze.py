import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R06.analyze import np, ci
from R19.run import HORIZONS

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==32*len(HORIZONS)
for n in HORIZONS:
    g = [r for r in rows if int(r['n'])==n]
    assert sorted(int(r['seed']) for r in g)==list(range(1900,1932))
    e = np.array([[abs(float(r[m])-float(r['truth'])) for m in
                   ('fixed','scaled','prior','zero')] for r in g])
    times = [float(r['enumeration_ns']) for r in g if r['enumeration_ns']]
    print(n,e.mean(0).round(5),ci(e[:,0]-e[:,1]),'no hits',sum(r['hits64']=='0' for r in g),
          'median oracle ns',np.median([int(r['oracle_ns']) for r in g]),
          'median enumeration ns',np.median(times) if times else 'unmeasured')
