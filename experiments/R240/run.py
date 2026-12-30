import csv
import sys
from itertools import combinations
from time import perf_counter
from pathlib import Path
from scipy.special import bdtr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R233.run import menu,laws,np

PAIRS = list(combinations(range(4),2))


def accuracy(p,maps,pairs,cuts):
    q = (p@maps)@np.eye(4)[pairs].sum(1).T
    assert q.min()>=0 and q.max()<1+1e-12
    cdf = bdtr(np.maximum(cuts,0),32,q.clip(0,1)[...,None])
    cdf[...,cuts<0] = 0
    local,glob = cdf.reshape(len(maps),6,2,9,len(pairs),len(cuts)).mean((0,1,3))
    return (1-local+glob)/2


def trial():
    from scipy.special import comb
    q = np.linspace(0,1,101)[:,None]
    j = np.arange(33)
    direct = np.cumsum(comb(32,j)*q**j*(1-q)**(32-j),axis=1)
    np.testing.assert_allclose(bdtr(j,32,q),direct,atol=1e-12)
    cuts = np.arange(-1,33)
    src = [laws(12,r) for r in (.3,.6,.9)]
    locked = []
    for seed in range(24000,24064):
        start = perf_counter()
        codes,_ = menu(seed,1)
        unique = {}
        for row in codes:
            unique.setdefault((row[:,None]==row).tobytes(),row)
        assert len(unique)>=64
        maps = np.eye(4)[list(unique.values())[:64]]
        a = np.stack([accuracy(p,maps[:32],[(1,2)],cuts)[0] for p in src])
        lo,_,hi = a.argmax(1)
        threshold = np.mean([(p@maps[:32])[:,:,1:3].sum(2).mean() for p in src[::2]])
        k = cuts[[a.mean(0).argmax(),lo,hi]]
        locked.append((seed,k,threshold,perf_counter()-start,maps[32:]))
    targets = [laws(32,r) for r in (.35,.85)]
    for seed,k,threshold,train,maps in locked:
        for r,rho in enumerate((.35,.85)):
            start = perf_counter()
            mix,low,high = accuracy(targets[r],maps,[(1,2)],k)[0]
            q = (targets[r]@maps)[:,:,1:3].sum(2).ravel()
            rng = np.random.default_rng([240,seed,r])
            audit = perf_counter()-start
            start = perf_counter()
            n = rng.binomial(32,rng.choice(q,size=(512,64))).cumsum(1)
            cost = perf_counter()-start
            for size in (1,4,16,64):
                weak = n[:,size-1]>32*size*threshold
                error = (weak!=(r==0)).mean()
                score = np.where(weak,low,high).mean()
                yield [seed,rho,size,threshold,mix,low,high,error,score,train,audit,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rho size threshold mix low high error score train_s audit_s cal_s'.split())
        out.writerows(trial())
