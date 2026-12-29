from pathlib import Path
from time import perf_counter
import sys
import csv
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R72.run import reference

ARMS = ('raw','scaled','blind','shuffle','constant')
SIZES = (4,6,8,10,12)


def observe(rng,L,p,order):
    # Exact multinomial sampling of endpoint counts, then one mixed midpoint.
    n = 8*L*L
    m = rng.binomial(n,2*p*(1-p))
    plus = rng.binomial(n-m,p*p/(p*p+(1-p)**2))
    signed = (2*plus+m-n)/n
    return np.column_stack((signed,np.where(m,order,0),np.full(len(p),1/L)))


def hits(rng,L,p,order):
    pos = np.zeros(len(p),int)
    hit = np.zeros(len(p),bool)
    for _ in range(L*L//2):
        pair = rng.binomial(2,p)
        first = np.where((pair==2)|((pair==1)&(order==1)),1,-1)
        hit |= pos+first>=L-1
        pos += 2*(pair-1)
    return hit


def sample(rng,L,n):
    k = rng.integers(-4,5,n)
    order = rng.choice([-1,1],n)
    p = .5+k/(8*L)
    return observe(rng,L,p,order),p,order,k


def design(x,arm):
    z,o,r = x.T
    if arm!='raw':
        z = z/r
    if arm=='blind':
        o = np.zeros_like(o)
    return np.column_stack([z**i*t for i in range(4) for t in (np.ones_like(r),r,o,r*o)])


def fit(a,y):
    mu = a.mean(0)
    sd = a.std(0)
    sd[sd<1e-12] = 1
    b = (a-mu)/sd
    coef = np.linalg.solve(b.T@b+np.eye(b.shape[1]),b.T@(y-y.mean()))
    return mu,sd,coef,y.mean()


def predict(model,a):
    mu,sd,coef,offset = model
    return np.clip((a-mu)/sd@coef+offset,0,1)


def train(seed,sizes=SIZES):
    rng = np.random.default_rng(seed)
    rows = []
    for L in sizes:
        x,p,o,_ = sample(rng,L,2048)
        rows.append((x,hits(rng,L,p,o).astype(float)))
    return np.vstack([x for x,y in rows]),np.concatenate([y for x,y in rows])


def test(seed,L,t):
    x,_,o,k = sample(np.random.default_rng([seed,1]),L,4096)
    return x,t[(o<0).astype(int),k+4]


def trial():
    locked = []
    for seed in range(10500,10532):
        start = perf_counter()
        x,y = train(seed)
        shared = perf_counter()-start
        for arm in ARMS:
            clock = perf_counter()
            target = np.random.default_rng([seed,2]).permutation(y) if arm=='shuffle' else y
            model = fit(design(x,arm),target) if arm!='constant' else y.mean()
            locked.append((seed,arm,model,shared,perf_counter()-clock))
    start = perf_counter()
    _,t = reference(24)
    audit = perf_counter()-start
    for seed,arm,model,shared,cost in locked:
        if arm==ARMS[0]:
            clock = perf_counter()
            x,y = test(seed,24,t)
            sample_s = perf_counter()-clock
        clock = perf_counter()
        pred = predict(model,design(x,arm)) if arm!='constant' else np.full_like(y,model)
        elapsed = perf_counter()-clock
        err = pred-y
        yield seed,arm,np.mean(err**2),np.abs(err).mean(),err.mean(),shared,cost,sample_s,elapsed,audit


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm mse mae bias train_s fit_s sample_s predict_s reference_s'.split())
        out.writerows(trial())
