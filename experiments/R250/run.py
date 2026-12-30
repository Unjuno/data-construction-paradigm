import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R248.run import np,laws,sensors,prepare,score,DIRECT
from R201.run import probabilities,A,B,ordered
from R233.run import R


def target(rho,h):
    base = laws(32,rho)
    lo = (1-h)*rho
    hi = lo+h
    assert abs((1-rho)*lo+rho*hi-rho)<1e-12
    a = base.reshape(6,2,9,27).copy()
    mix = (1-rho)*laws(32,lo)+rho*laws(32,hi)
    a[:,0] = mix.reshape(a.shape)[:,0]
    if h==0:
        np.testing.assert_allclose(a.reshape(base.shape),base,atol=1e-12)
    if h==1:
        np.testing.assert_allclose(a[:,0],a[:,1],atol=1e-12)
    return a.reshape(base.shape)


def trial():
    src = [laws(12,r) for r in (.3,.6,.9)]
    locked = []
    for seed in range(25000,25032):
        start = perf_counter()
        maps = sensors(seed)
        _,v,total = prepare(maps[:32],src)
        cut = np.where(total.mean(0)<1e-12,DIRECT,(total.T@v).argmax(1))
        locked.append((seed,maps[32:],cut,v.sum(0).argmax(),perf_counter()-start))
    for rho in (.35,.85):
        targets = [target(rho,h) for h in (0,.5,.9,1)]
        for seed,maps,cut,fixed,train in locked:
            for arm,p in enumerate(targets):
                start = perf_counter()
                _,v,total = prepare(maps,[p])
                u = total.T@v
                scores = [score(u,cut),score(u,DIRECT),v[:,fixed].sum(),v.max(1).sum()]
                if arm==3:
                    np.testing.assert_allclose(scores,.5,atol=1e-9,rtol=0)
                yield [rho,seed,arm,*scores,train,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed arm pooled direct fixed oracle train_s audit_s'.split())
        out.writerows(trial())
