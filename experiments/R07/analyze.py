import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from R06.analyze import read, np, t

m = read(sys.argv[1])
for n in (16,64):
    for s in ('random','permuted','raw','kinetic','constant'):
        a = m[s,'velocity',n]
        assert len(a)==32
        diff = a-m['kinetic','velocity',n]
        d = t.ppf(.9875,31)*diff.std(ddof=1)/np.sqrt(32)
        print(n,s,a.mean(),diff.mean(),diff.mean()-d,diff.mean()+d)
    print('reverse',*[m[s,'kinetic',n].mean() for s in ('velocity','random','constant')])
