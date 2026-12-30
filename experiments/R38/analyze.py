import sys
import csv
from pathlib import Path
from scipy.stats import t
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R37.analyze import np

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(r['target'],r['method'],int(r['seed'])):float(r['normalized']) for r in rows}
assert len(a)==len(rows)==32*24
for k in sorted({r['target'] for r in rows}):
    s,i,f,c = [np.array([a[k,m,j] for j in range(3800,3832)]) for m in
               ('shared','independent','full','constant')]
    print(k, np.mean([s,i,f,c],axis=1))
    if k in ('terminal','original'):
        d = i-s if k=='original' else s-i
        print('primary',d.mean(),t.interval(.975,31,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(32)))
print('selection seconds',sum(float(r['selection_s']) for r in rows)/24)
