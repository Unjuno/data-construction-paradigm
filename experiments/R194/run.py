import csv
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R179.run import np,MAP,targets,SPACINGS
from R131.run import passage,path_laws

I = np.eye(10)
idx = np.indices((10,)*4).reshape(4,-1)
H = np.column_stack([(I[a]+I[b])/2 for a,b in (idx[:2],idx[2:])])
P = np.eye(63)
P[3:,3:] = np.roll(np.eye(60),30,axis=0)
S = (np.eye(63)+P)/2


@lru_cache(None)
def table(L,rho):
    p = .5+np.arange(-4,5)/(8*L)
    v = np.stack([passage(L,p,rho),(1-rho)*passage(L,p,0.)+rho*p**2],axis=-1).transpose(1,0,2)
    if L==32:
        np.testing.assert_allclose(v,targets(rho),atol=1e-12,rtol=0)
    return v


def states(L,rho,d):
    for j,p in enumerate(.5+np.arange(-4,5)/(8*L)):
        for m in (0,1):
            probs = np.stack([path_laws(p,rho if m else rho**s,3)[1][m]@MAP for s in (d,d,2,4)])
            for i,o in enumerate((1,-1)):
                b = np.array([1,1/L,o/L])
                B = np.kron(np.eye(2),np.kron(b[:,None],I))
                yield b,B,probs,table(L,rho)[j,i,m]


def enumeration(b,B,probs):
    q = np.prod(probs[np.arange(4)[:,None],idx],axis=0)
    np.testing.assert_allclose(q.sum(),1)
    x = np.column_stack([np.broadcast_to(b,(len(q),3)),H@B.T])
    return q,x


def train():
    gram = np.zeros((63,63))
    rhs = np.zeros(63)
    n = 0
    for L in (8,10,12):
        for rho in (.3,.9):
            for b,B,probs,y in states(L,rho,5):
                mean = np.r_[b,B@probs.reshape(2,2,10).mean(1).ravel()]
                second = np.outer(mean,mean)
                for k,p in enumerate(probs):
                    block = B[:,10*(k//2):10*(k//2+1)]
                    second[3:,3:] += block@(np.diag(p)-np.outer(p,p))@block.T/4
                if n%53==0:
                    q,x = enumeration(b,B,probs)
                    np.testing.assert_allclose(q@x,mean,atol=1e-12)
                    np.testing.assert_allclose((x.T*q)@x,second,atol=1e-12)
                gram += second
                rhs += y*mean
                n += 1
    def solve(M):
        return np.linalg.solve(M@gram@M/n+.01/24576*np.eye(63),M@rhs/n)
    w = solve(np.eye(63))
    return np.column_stack([w,S@w,S@solve(S)])


def trial():
    start = perf_counter()
    weights = train()
    setup = perf_counter()-start
    start = perf_counter()
    for d in SPACINGS:
        for rho in (.45,.75):
            for j,(b,B,p,y) in enumerate(states(32,rho,d)):
                q,x = enumeration(b,B,p)
                pred = x@weights
                loss = q@(np.clip(pred,0,1)-y)**2
                h = pred[:,0]-pred[:,1]
                yield [d,rho,j,*loss,q@(h*h),2*q@(h*(pred[:,1]-y)),setup,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('spacing rho state original averaged pooled energy cross setup_s cumulative_s'.split())
        out.writerows(trial())
