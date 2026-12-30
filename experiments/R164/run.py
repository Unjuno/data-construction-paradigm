import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R158.run import np,PERM,targets
from R147.run import MAP

DESIGNS = [(16,1),(8,1),(8,2),(4,1),(4,5),(2,1),(2,11)]


def hit(rng,L,p,o,m,rho):
    pos = np.zeros(len(p),int)
    hit = np.zeros(len(p),bool)
    common = rng.random(len(p))<rho
    for i in range(L*L//2):
        fresh = rng.binomial(2,p)
        if i==0:
            pair = fresh
        else:
            keep = np.where(m,common,rng.random(len(p))<rho)
            pair = np.where(keep,pair,fresh)
        first = np.where((pair==2)|((pair==1)&(o==1)),1,-1)
        hit |= pos+first>=L-1
        pos += 2*(pair-1)
    return hit.astype(float)


def batch(seed,L,split,n,rho,table=None):
    rng = np.random.default_rng([seed,L,split])
    k = rng.integers(-4,5,n)
    p = .5+k/(8*L)
    o = rng.choice([-1,1],n)
    m = rng.integers(2,size=n)
    v = rng.integers(6,size=(n,1))
    y = hit(rng,L,p,o,m,rho) if table is None else table[k+4,(o<0).astype(int),m]
    base = np.column_stack([np.ones(n),np.full(n,1/L),o/L])
    features = []
    draws = rng.binomial(2,p[:,None],size=(n,48))
    keep = rng.random((n,48))<rho
    for size,d in DESIGNS:
        x = draws.reshape(n,size,-1).copy()
        flags = keep.reshape(x.shape)
        for j in range(1,x.shape[2]):
            same = np.where(m[:,None],flags[:,:,0],flags[:,:,j])
            x[:,:,j] = np.where(same,x[:,:,j-1],x[:,:,j])
        z = PERM[v,9*x[:,:,0]+3*x[:,:,d]+x[:,:,2*d]]
        f = MAP[z].mean(1)
        np.testing.assert_allclose(f.sum(1),1)
        features.append(np.column_stack([base]+[b[:,None]*f for b in base.T]))
    return np.stack(features),y


def source(seed,j,n,rho):
    x,y = zip(*(batch(seed,L,j,n,rho) for L in (8,10,12)))
    return np.concatenate(x,axis=1),np.concatenate(y)


def score(x,y,w):
    return ((np.clip((x@w).squeeze(-1),0,1)-y)**2).mean(1)


def trial(rho):
    clock = perf_counter()
    table = targets(rho)
    ref = perf_counter()-clock
    for seed in range(16400,16432):
        clock = perf_counter()
        x,y = source(seed,0,4096,rho)
        xt = x.transpose(0,2,1)
        w = np.linalg.solve(xt@x+.01*np.eye(x.shape[-1]),xt@y[:,None])
        val = score(*source(seed,1,2048,rho),w)
        j = val.argmin()
        search = perf_counter()-clock
        clock = perf_counter()
        loss = score(*batch(seed,32,2,4096,rho,table),w)
        audit = perf_counter()-clock
        for i,pair in enumerate(DESIGNS):
            yield [rho,seed,*pair,int(i==j),val[i],loss[i],search,audit,ref]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('rho seed views spacing selected validation mse search_s audit_s ref_s'.split())
        for rho in (.3,.6,.9):
            w.writerows(trial(rho))
