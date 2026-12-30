import csv
import sys
from functools import lru_cache
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R324.run import select,plan,observe,score,GAPS,SHIFTS,np
from R319.run import SITES,N

GRID = np.arange(-8,17)
BITS = 1<<np.arange(len(SITES))


@lru_cache(None)
def table(gap):
    # Conditional pattern masses per start. All starts outside the field are silent.
    total = {}
    for offsets in ((0,),(0,1,gap,gap+1)):
        visible = np.zeros(N,dtype=np.int64)
        for j in offsets:
            visible[(SITES-j)%N] |= BITS
        for start in np.flatnonzero(visible):
            mask = int(visible[start])
            sub = mask
            while sub:
                prob = .5*15**sub.bit_count()/16**mask.bit_count()
                total.setdefault(sub,np.zeros(N))[start] += prob
                sub = (sub-1)&mask
    total[0] = 1-sum(total.values())
    keys = list(total)
    m = np.stack(list(total.values()))
    assert m.min()>=0
    np.testing.assert_allclose(m.sum(0),1,rtol=0,atol=1e-13)
    w = .2/(N-8)
    good = (np.arange(8)-GRID[:,None])%N
    likelihood = w*m.sum(1)[:,None]+(.1-w)*m[:,good].sum(2)
    np.testing.assert_allclose(likelihood.sum(0),1,atol=1e-12,rtol=0)
    for d in (-8,4,16):
        brute = m@np.where((np.arange(N)+d)%N<8,.1,w)
        np.testing.assert_allclose(brute,likelihood[:,d+8],atol=1e-13,rtol=0)
    return dict(zip(keys,likelihood))


def estimate(obs,h):
    lookup = table(h)
    p = np.ones(len(GRID))
    for key in obs@BITS:
        if key not in lookup:
            return None
        p *= lookup[key]
    return GRID[np.searchsorted(p.cumsum(),p.sum()/2)]


def trial():
    for seed in range(325000,325064):
        for g in GAPS:
            sites = (0,1,g,g+1)
            for d in SHIFTS:
                obs = observe(seed,g,d)[0][:16]
                start = perf_counter()
                z,base,_,full,h,c = plan(obs)
                shift = estimate(obs,h) if h>=0 else None
                med = -round(c-3.5) if h>=0 else 0
                a = med if shift is None else shift
                j = select(z,h,-a) if h>=0 else base
                zz = np.vstack((z[:5],np.arange(8)-a))
                k = select(zz,h,-a) if h>=0 else base
                cost = perf_counter()-start
                vals = [score(v,sites,d) for v in (z[full],z[j],zz[k],z[base])]
                yield [seed,g,d,h,med,a,int(shift is None),*vals,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gap shift estimate median inferred fallback original rank rebuilt span seconds'.split())
        out.writerows(trial())
