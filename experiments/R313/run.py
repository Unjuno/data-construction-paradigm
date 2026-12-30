import csv
import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R312.run import SHAPES,panel,mixed,expected,score,np,GAP,N

HELD = [s for s in combinations(range(8),4) if s[0]==0 and s not in SHAPES]
assert len(HELD)==33


def risks(z,layouts=HELD):
    # Possible nonzero starts are in [-17,17] before wrapping.
    starts = np.arange(-17,18)
    w = np.where(starts%N<8,.1,.2/(N-8))
    sites = np.array(layouts)
    delta = z[:,None,None]+np.array([2,4,6])[None,:,None]-starts
    mask = np.zeros((len(sites),N),bool)
    mask[np.arange(len(sites))[:,None],sites] = True
    k = mask[:,delta%N].sum(1)
    return GAP/2*(1-(1-(1+15*k)/16.**k)@w)


def trial():
    for seed in range(313000,313128):
        data = panel(seed)
        a,b = [mixed(*data,s) for s in SHAPES]
        locked = []
        for arm,x in enumerate((a,b,np.where(np.arange(len(a))[:,None]%2,b,a))):
            start = perf_counter()
            idx = expected(np.random.default_rng([seed,1]),x,True,True)
            locked.append((arm,data[2][idx]-12,perf_counter()-start))
        for arm,z,cost in locked:
            values = risks(z)
            if seed==313000:
                np.testing.assert_allclose(values,[[score(z,s,d) for d in (2,4,6)] for s in HELD])
            for sites,v in zip(HELD,values):
                yield [seed,arm,','.join(map(str,z)),'s'+''.join(map(str,sites)),*v,v.mean(),cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm offsets sites two four six mae fit_s'.split())
        out.writerows(trial())
