import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R200.run import np,probabilities,train,states,risk,MAP,DESIGNS
from R131.run import path_laws

A = [(1,2),(2,3),(3,1)]
B = [(b,a) for a,b in A]


def ordered(p,rho,gaps,m):
    if m:
        return path_laws(p,rho,3)[1][1]
    a = probabilities(p)
    T = rho*np.eye(3)+(1-rho)*a
    def power(d):
        return np.linalg.matrix_power(T,d)
    return np.mean([(a[:,None,None]*power(g)[:,:,None]*power(h)[None,:,:]).ravel()
                    for g,h in gaps],axis=0)


def trial():
    assert not set(A)&set(B)
    for f in (lambda g,h:g,lambda g,h:h,lambda g,h:g+h):
        assert sorted(f(*v) for v in A)==sorted(f(*v) for v in B)
    start = perf_counter()
    w = train()
    for rho in (0.,.45,.75,1.):
        rows = list(states(32,rho,3)) if 0<rho<1 else None
        for j in range(36):
            p = .5+(j//4-4)/256
            m = (j//2)%2
            x,y,c,d = [ordered(p,rho,gaps,m) for gaps in (A,B,DESIGNS['same'],DESIGNS['opposite'])]
            np.testing.assert_allclose(np.stack([x,y,c,d]).sum(1),1)
            loss = [np.nan]*3
            if rows:
                b,M,probs,target = rows[j]
                def score(v):
                    q = probs.copy()
                    q[:2] = v@MAP
                    return risk(w,b,M,q,target)[0]
                loss = abs(score(x)-score(y))
            yield [rho,j,m,1.,abs(x-y).sum()/2,abs(c-d).sum()/2,*loss,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho state law schedule_tv tv control original averaged pooled elapsed_s'.split())
        out.writerows(trial())
