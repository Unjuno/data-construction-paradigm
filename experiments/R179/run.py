import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R164.run import np,MAP,PERM,hit,targets
from R166.run import STAT
from R165.run import fit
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
    for size in (4,):
        x = draws.reshape(n,size,-1).copy()
        flags = keep.reshape(x.shape)
        for j in range(1,x.shape[2]):
            same = np.where(m[:,None],flags[:,:,0],flags[:,:,j])
            x[:,:,j] = np.where(same,x[:,:,j-1],x[:,:,j])
        for d in SPACINGS:
            z = PERM[v,9*x[:,:,0]+3*x[:,:,d]+x[:,:,2*d]]
            f = MAP[z].mean(1)
            np.testing.assert_allclose(f.sum(1),1)
            features.append(np.column_stack([base]+[b[:,None]*f for b in base.T]))
    return np.stack(features),y,m

from R178.run import orders,evaluate,corrected
from R176.run import moments
from R167.run import batch as original

SPACINGS = (1,3,5)


def fit_endpoint(seed,p):
    rows = [batch(seed,L,0,4096,p) for L in (8,10,12)]
    x = np.concatenate([r[0] for r in rows],axis=1)
    y = np.concatenate([r[1] for r in rows])
    xt = x.transpose(0,2,1)
    w = np.linalg.solve(xt@x+.01*np.eye(33),xt@y[:,None])
    return w[:,:,0],np.stack([moments(f).mean(0) for f in rows[-1][0]])


def trial():
    start = perf_counter()
    tables = {p:targets(p) for p in (.45,.75)}
    ref = perf_counter()-start
    for seed in range(17900,17932):
        start = perf_counter()
        (a,left),(b,right) = [fit_endpoint(seed,p) for p in (.3,.9)]
        params = [(l[0],r[0],(r[1]-l[1])/(r[0]-l[0])) for l,r in zip(left,right)]
        setup = perf_counter()-start
        start = perf_counter()
        rows = [batch(seed,32,j,4096,p,tables[p]) for j,p in [(172,.45),(173,.75)]]
        if seed==17900:
            np.testing.assert_array_equal(rows[0][0][-1],original(seed,32,172,4096,.45,tables[.45])[0])
        xx = np.concatenate([r[0] for r in rows],axis=1)
        y,m = [np.concatenate(v) for v in list(zip(*rows))[1:]]
        for i,d in enumerate(SPACINGS):
            x = xx[i]
            features = moments(x)
            for h in (0,1):
                idx = i if h else 2
                low,high = [np.clip(x@w[idx],0,1) for w in (a,b)]
                data = np.column_stack([features,low-y,high-low,m])
                for rate,row in orders(seed,data):
                    if rate not in (-1,.25):
                        continue
                    for c in (0,1):
                        par = params[i if c else 2]
                        result = evaluate(row,par,64)
                        raw,noise = corrected(row,par,64)
                        flag = abs(raw-noise)>.0005
                        yield [seed,d,h,rate,c,int(flag),result[5 if flag else 4],result[4],result[5],setup,perf_counter()-start,ref]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed spacing head flip calibration reject mse adaptive pooled setup_s cumulative_s ref_s'.split())
        out.writerows(trial())
