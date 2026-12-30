import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R311.run import expected,np,risk

SHAPES = ((0,1,2,3),(0,1,6,7))
N = 8192
GAP = .75*(np.exp(N/2*np.log1p(-1/N))-np.exp(N/2*np.log1p(-4/N)))


def score(z,sites,d):
    assert len(set(z%N))==8 and len(set(sites))==4
    idx = (z[:,None]+d-np.array(sites))%N
    start,k = np.unique(idx,return_counts=True)
    hit = 1-(1+15*k)/16.**k
    return GAP/2*(1-hit@np.where(start<8,.1,.2/(N-8)))


def check():
    for sites in SHAPES:
        assert np.isin(np.arange(N),sites).mean()==4/N
        for z in (np.arange(8),np.arange(-9,7,2)):
            for d in (2,4,6):
                k = np.isin((z+d-np.arange(N)[:,None])%N,sites).sum(1)
                miss = (1+15*k)/16.**k
                exact = GAP/2*(.8*miss[:8].mean()+.2*miss[8:].mean())
                np.testing.assert_allclose(score(z,sites,d),exact,atol=1e-14,rtol=0)
                if sites==SHAPES[0]:
                    np.testing.assert_allclose(exact,risk(z,shift=d),atol=1e-14,rtol=0)


def panel(seed,n=2048):
    rng = np.random.default_rng(seed)
    start = rng.integers(8,size=(2,n,1))
    start += 8*(rng.random(start.shape)>=.8)*rng.integers(1,64,size=start.shape)
    rel = (np.arange(-12,20)-start)%512
    detect = (rng.integers(4,size=rel.shape+(2,))!=0).any(-1)
    assert ((rel[0]==0)&detect[0]).sum(1).max()<=1
    return rel[1],detect[1],rng.permutation(24)


def mixed(rel,detect,perm,sites):
    x = np.isin(rel,sites)&detect
    m = len(x)//2
    return np.vstack((x[:m,:24],x[m:,8:]))[:,perm]


def trial():
    check()
    for seed in range(312000,312128):
        data = panel(seed)
        locked = []
        for source,sites in enumerate(SHAPES):
            x = mixed(*data,sites)
            for arm in range(3):
                start = perf_counter()
                idx = expected(np.random.default_rng([seed,1]),x,arm==2,arm!=0)
                locked.append((source,arm,data[2][idx]-12,perf_counter()-start))
        for source,arm,z,cost in locked:
            for target,sites in enumerate(SHAPES):
                vals = [score(z,sites,d) for d in (2,4,6)]
                yield [seed,source,arm,target,','.join(map(str,z)),*vals,np.mean(vals),cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed source arm target offsets two four six mae fit_s'.split())
        out.writerows(trial())
