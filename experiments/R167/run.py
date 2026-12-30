import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R164.run import np,MAP,PERM,hit,targets
from R166.run import STAT
from R165.run import fit

EQ = (MAP.T@STAT)/MAP.sum(0)
np.testing.assert_allclose(MAP@EQ,STAT)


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
    for size,d in [(4,5)]:
        x = draws.reshape(n,size,-1).copy()
        flags = keep.reshape(x.shape)
        for j in range(1,x.shape[2]):
            same = np.where(m[:,None],flags[:,:,0],flags[:,:,j])
            x[:,:,j] = np.where(same,x[:,:,j-1],x[:,:,j])
        z = PERM[v,9*x[:,:,0]+3*x[:,:,d]+x[:,:,2*d]]
        f = MAP[z].mean(1)
        np.testing.assert_allclose(f.sum(1),1)
        features.append(np.column_stack([base]+[b[:,None]*f for b in base.T]))
    return features[0],y,m


def equality(x):
    return x[:,3:13]@EQ


def train(seed,p):
    rows = [batch(seed,L,0,4096,p) for L in (8,10,12)]
    x,y = [np.concatenate(col) for col in list(zip(*rows))[:2]]
    w = np.linalg.solve(x.T@x+.01*np.eye(x.shape[1]),x.T@y)
    if seed==16500:
        np.testing.assert_allclose(w,fit(seed,p)[0][4,:,0],atol=1e-8)
    return w,equality(rows[-1][0]).mean()


def trial():
    start = perf_counter()
    tables = {p:targets(p) for p in (.45,.75)}
    ref = perf_counter()-start
    for seed in range(16500,16532):
        start = perf_counter()
        (a,lo),(b,hi) = [train(seed,p) for p in (.3,.9)]
        assert lo<hi
        setup = perf_counter()-start
        for p,t in tables.items():
            start = perf_counter()
            x,y,m = batch(seed,32,167,4096,p,t)
            low,high = [np.clip(x@v,0,1) for v in (a,b)]
            w = np.clip((equality(x)-lo)/(hi-lo),0,1)
            loss = np.stack([(low+u*(high-low)-y)**2 for u in (w,.5,(p-.3)/.6,np.roll(w,1))])
            cost = perf_counter()-start
            for j in range(2):
                ix = m==j
                yield [seed,p,j,ix.sum(),w[ix].mean(),*loss[:,ix].mean(1),setup,cost,ref]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rho law n weight own midpoint informed shift setup_s audit_s ref_s'.split())
        out.writerows(trial())
