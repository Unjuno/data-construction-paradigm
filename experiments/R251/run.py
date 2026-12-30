import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R248.run import np,laws,sensors,prepare,score,DIRECT
from R201.run import probabilities,A,B,ordered
from R233.run import R


from R250.run import target as reference


def spaced(rho,h,d):
    x = laws(32,rho).reshape(6,2,9,27)
    for i,(g,j) in enumerate(A+B):
        for k in range(-4,5):
            a = probabilities(.5+k/256)
            def transition(q,n):
                power = q**(d*n)
                t = power*np.eye(3)+(1-power)*a
                if d==8:
                    direct = np.linalg.matrix_power(q*np.eye(3)+(1-q)*a,d*n)
                    np.testing.assert_allclose(t,direct,atol=1e-12,rtol=0)
                return t
            def triple(q):
                return (a[:,None,None]*transition(q,g)[:,:,None]*transition(q,j)[None,:,:]).ravel()
            lo = (1-h)*rho
            x[i,0,k+4] = (1-rho)*triple(lo)+rho*triple(lo+h)
    if h==1:
        np.testing.assert_allclose(x[:,0],x[:,1],atol=1e-12)
    x = x.reshape(108,27)
    if d==1:
        np.testing.assert_allclose(x,reference(rho,h),atol=1e-12)
    return x


def trial():
    src = [laws(12,r) for r in (.3,.6,.9)]
    locked = []
    for seed in range(25100,25132):
        start = perf_counter()
        maps = sensors(seed)
        _,v,total = prepare(maps[:32],src)
        cut = np.where(total.mean(0)<1e-12,DIRECT,(total.T@v).argmax(1))
        locked.append((seed,maps[32:],cut,v.sum(0).argmax(),perf_counter()-start))
    for rho in (.35,.85):
        start = perf_counter()
        targets = [spaced(rho,.9,d) for d in (1,8,64,2**32)]+[spaced(rho,1,2**32)]
        generation = perf_counter()-start
        for seed,maps,cut,fixed,train in locked:
            for arm,p in enumerate(targets):
                start = perf_counter()
                _,v,total = prepare(maps,[p])
                u = total.T@v
                scores = [score(u,cut),score(u,DIRECT),v[:,fixed].sum(),v.max(1).sum()]
                if arm==4:
                    np.testing.assert_allclose(scores,.5,atol=1e-9,rtol=0)
                yield [rho,seed,arm,*scores,generation,train,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed arm pooled direct fixed oracle generation train_s audit_s'.split())
        out.writerows(trial())
