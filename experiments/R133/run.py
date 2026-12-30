import sys
import csv
from pathlib import Path
from time import perf_counter
from functools import lru_cache
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R131.run import np,path_laws
from R118.run import residual,histogram


def simulate(rng,p,global_mode,v,rho=.6):
    shape = (len(p),v)
    draws = rng.binomial(2,p[:,None,None],size=(*shape,3))
    first = rng.random(shape)<rho
    second = np.where(global_mode[:,None],first,rng.random(shape)<rho)
    i = draws[:,:,0]
    j = np.where(first,i,draws[:,:,1])
    k = np.where(second,j,draws[:,:,2])
    return 9*i+3*j+k


def data(seed,L=8,n=2048,v=16,rho=.6):
    rng = np.random.default_rng(seed)
    p = .5+rng.integers(-4,5,n)/(8*L)
    mode = rng.integers(2,size=n)
    x = simulate(rng,p,mode,v,rho)
    return x,rng.permuted(x,axis=0)


def covariance(x):
    n,v = x.shape
    world = np.bincount((x+27*np.arange(n)[:,None]).ravel(),minlength=27*n).reshape(n,27)
    view = np.bincount((x+27*np.arange(v)).ravel(),minlength=27*v).reshape(v,27)
    total = world.sum(0)
    matched = world.T@world-np.diag(total)
    product = np.outer(total,total)-view.T@view
    return (matched-product/n)/((n-1)*v*(v-1))


def population(L=8,rho=.6):
    return np.vstack([path_laws(.5+k/(8*L),rho,3)[1] for k in range(-4,5)])


def spectral(c):
    vals,vec = np.linalg.eigh(c)
    mask = vec[:,-1]>0
    return mask^mask[0],vals[-1],vals[-2]


@lru_cache(None)
def reference():
    old = np.genfromtxt(root/'R131/matched.csv',delimiter=',',names=True)
    w = old[(old['L']==32)&(old['rho']==.6)]['ambiguity'].reshape(9,2).mean(1)
    seq = path_laws(.5,.6,3)[0]
    i,j,k = seq.T
    known = (i==j)^(j==k)
    return population(32).reshape(9,2,27),w,known,histogram(16,2)


def audit(mask):
    laws,w,known,hist = reference()
    p = laws@mask
    frac = np.abs(p[:,0]-p[:,1])/(abs(laws[:,0]-laws[:,1]).sum(1)/2)
    losses = [r*residual(hist,np.column_stack([x,1-x])) for r,x in zip(w,p)]
    return frac.mean(),np.mean(losses),int(np.array_equal(mask,known))


def lock():
    for seed in range(13300,13332):
        start = perf_counter()
        views = data(seed)
        setup = perf_counter()-start
        for name,x in zip(('paired','shuffle'),views):
            clock = perf_counter()
            yield seed,name,*spectral(covariance(x)),setup,perf_counter()-clock
    start = perf_counter()
    yield -1,'population',*spectral(np.cov(population().T,bias=True)),0,perf_counter()-start


if __name__=='__main__':
    locked = list(lock())
    locked.append((-1,'relation',reference()[2],0,0,0,0))
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm mask top next setup_s fit_s tv mse exact audit_s'.split())
        for seed,name,mask,*stats in locked:
            clock = perf_counter()
            metrics = audit(mask)
            out.writerow([seed,name,''.join(map(str,mask.astype(int))),*stats,*metrics,perf_counter()-clock])
