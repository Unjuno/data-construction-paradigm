import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R186.run import np,paths,read,weight,SPACINGS
from R179.run import hit,PERM,MAP,STAT,targets
from R167.run import EQ


def sample(seed,L,split,rho,n,table=None):
    rng = np.random.default_rng([seed,L,split])
    k = rng.integers(-4,5,n)
    o = rng.choice([-1,1],n)
    m = rng.integers(2,size=n)
    v = rng.integers(6,size=(n,1))
    if table is None:
        y = hit(rng,L,.5+k/(8*L),o,m,rho)
    else:
        y = table[k+4,(o<0).astype(int),m]
    x,perm = paths(seed,L,split,rho,n)
    np.testing.assert_array_equal(v,perm)
    codes = np.stack([PERM[v,9*x[:,:,0]+3*x[:,:,d]+x[:,:,2*d]] for d in range(1,6)])
    base = np.column_stack([np.ones(n),np.full(n,1/L),o/L])
    return codes,base,y


def features(codes,base,count=2):
    h = MAP[codes[:,:count]].mean(1)
    np.testing.assert_allclose(h@EQ,STAT[codes[:,:count]].mean(1),atol=1e-12)
    return np.column_stack([base]+[b[:,None]*h for b in base.T])


def dataset(seed,table=None):
    if table is None:
        rows = [sample(seed,L,j,p,4096) for L in (8,10,12) for j,p in enumerate((.3,.9))]
        return tuple(np.concatenate(col,axis=axis) for col,axis in zip(zip(*rows),(1,0,0)))
    rows = [sample(seed,32,1880+j,p,4096,table[p]) for j,p in enumerate((.45,.75))]
    return tuple(np.stack(col,axis=axis+1).reshape(*col[0].shape[:axis],8192,*col[0].shape[axis+1:])
                 for col,axis in zip(zip(*rows),(1,0,0)))


def fit(data,count=2):
    codes,base,y = data
    x = np.stack([features(z,base,count) for z in codes[::2]])
    xt = x.transpose(0,2,1)
    return np.linalg.solve(xt@x+.01*np.eye(33),xt@y[:,None])[:,:,0]


def routes(codes,i):
    x,y = STAT[codes[2*i,:,:2]].T.reshape(2,32,256)
    delta = y-x
    contrasts = x-STAT[codes[[1,3],:,0]].reshape(2,32,256)
    w = np.stack([weight(delta,c) for c in contrasts])
    for u in (w,.5,0.):
        a,b = contrasts.mean(2)+u*delta.mean(1)
        pred = np.where(a*b<=0,1,np.where(a>0,0,2))
        assert np.all((pred==1)==((np.minimum(a,b)<=0)&(np.maximum(a,b)>=0)))
        yield pred


def risks(data,heads,i,count=2):
    codes,base,y = data
    pred = np.clip(features(codes[2*i],base,count)@heads.T,0,1)
    return ((pred-y[:,None])**2).reshape(32,256,3).mean(1)


def trial():
    start = perf_counter()
    tables = {p:targets(p) for p in (.45,.75)}
    ref = perf_counter()-start
    for seed in range(18800,18832):
        start = perf_counter()
        heads = fit(dataset(seed))
        setup = perf_counter()-start
        start = perf_counter()
        data = dataset(seed,tables)
        for i,d in enumerate(SPACINGS):
            risk = risks(data,heads,i)
            for j,route in enumerate(routes(data[0],i)):
                chosen = risk[np.arange(32),route]
                for b in range(32):
                    yield [seed,d,j,b,SPACINGS[route[b]],chosen[b],*risk[b],setup,perf_counter()-start,ref]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed spacing rule batch chosen mse one three five setup_s cumulative_s ref_s'.split())
        out.writerows(trial())
