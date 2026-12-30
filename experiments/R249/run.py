import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R248.run import np,laws,sensors,prepare,score,DIRECT
from R201.run import probabilities,A,B,ordered
from R233.run import R


def block(a,rho,g,h):
    n = int(1/(1-rho))
    weight = (1-rho-1/(n+1))/(1/n-1/(n+1))
    assert 0<=weight<=1
    same = np.eye(3)
    fresh = np.tile(a,(3,1))
    out = np.zeros((3,3,3))
    for length,w in ((n,weight),(n+1,1-weight)):
        for offset in range(length):
            b,c = (offset+g)//length,(offset+g+h)//length
            first = same if b==0 else fresh
            second = same if b==c else fresh
            out += w/length*a[:,None,None]*first[:,:,None]*second[None,:,:]
    return out.ravel()


def target(rho):
    periodic = []
    control = []
    for g,h in A+B:
        for m in (0,1):
            for k in range(-4,5):
                p = .5+k/256
                a = probabilities(p)
                near = block(a,rho,1,0)
                np.testing.assert_allclose(near,ordered(p,rho,[(1,0)],0),atol=1e-12)
                global_adj = rho*np.eye(3)*a[:,None]+(1-rho)*np.outer(a,a)
                np.testing.assert_allclose(near.reshape(3,3,3).sum(2),global_adj,atol=1e-12)
                control.append(near)
                periodic.append(ordered(p,rho,[(g,h)],1) if m else block(a,rho,g,h))
    x = np.stack(periodic)
    np.testing.assert_allclose(x.sum(1),1)
    np.testing.assert_allclose(x[:54,R],x[54:],atol=1e-12)
    base = laws(32,rho)
    assert np.max(abs(x-base))>1e-4
    return base,x,np.stack(control)


def trial():
    src = [laws(12,r) for r in (.3,.6,.9)]
    locked = []
    for seed in range(24900,24964):
        start = perf_counter()
        maps = sensors(seed)
        _,v,total = prepare(maps[:32],src)
        cut = np.where(total.mean(0)<1e-12,DIRECT,(total.T@v).argmax(1))
        locked.append((seed,maps[32:],cut,v.sum(0).argmax(),perf_counter()-start))
    for rho in (.35,.85):
        targets = target(rho)
        for seed,maps,cut,fixed,train in locked:
            for arm,p in enumerate(targets):
                start = perf_counter()
                _,v,total = prepare(maps,[p])
                u = total.T@v
                scores = [score(u,cut),score(u,DIRECT),v[:,fixed].sum()]
                if arm==2:
                    np.testing.assert_allclose(scores,.5,atol=1e-9,rtol=0)
                yield [rho,seed,arm,*scores,train,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed arm pooled direct fixed train_s audit_s'.split())
        out.writerows(trial())
