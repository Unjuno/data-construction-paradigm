from pathlib import Path
from time import perf_counter
from scipy.stats import binom
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R108.run import np,ARMS,choose,fit,predict,features,reference
from R105.run import hits,SIZES


def sample(rng,L,n):
    k = rng.integers(-4,5,n)
    o = rng.choice([-1,1],n)
    p = .5+k/(8*L)
    pairs = rng.binomial(2,p[:,None],size=(n,128))
    z = pairs.sum(1)/128-1
    obs = np.where((pairs==1).any(1),o,0)
    return np.column_stack((z,obs,np.full(n,1/L))),p,o,k


def train(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for L in SIZES:
        x,p,o,_ = sample(rng,L,2048)
        rows.append((x,hits(rng,L,p,o).astype(float)))
    return np.vstack([x for x,y in rows]),np.concatenate([y for x,y in rows])


def lock(seed):
    start = perf_counter()
    x,y = train(seed)
    shared = perf_counter()-start
    for arm in (*ARMS,'constant','oracle'):
        start = perf_counter()
        if arm in ARMS:
            _,a,b,_,_ = choose(x,y,arm,seed)
            model = fit(features(x,a,b),y)
        else:
            a,b,model = 0,0,y.mean()
        yield seed,arm,a,b,shared,perf_counter()-start,model


def posterior(p,t):
    weights = binom.pmf(np.arange(257)[:,None],256,p)
    np.testing.assert_allclose(weights.sum(0),1,atol=1e-12,rtol=0)
    return (weights/weights.sum(1,keepdims=True))@np.vstack((t,t.mean(0))).T


if __name__=='__main__':
    rows = [r for seed in range(10900,10932) for r in lock(seed)]
    start = perf_counter()
    p,t = reference(28)
    tab = posterior(p,t)
    audit = perf_counter()-start
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm a b train_s fit_s mse mae test_s predict_s audit_s'.split())
        for seed,arm,a,b,shared,cost,model in rows:
            if arm=='grid':
                clock = perf_counter()
                x,_,o,k = sample(np.random.default_rng([seed,1]),28,4096)
                y = t[(o<0).astype(int),k+4]
                sample_s = perf_counter()-clock
            clock = perf_counter()
            if arm=='oracle':
                pred = tab[((x[:,0]+1)*128).astype(int),np.where(x[:,1]==0,2,x[:,1]<0)]
            elif arm=='constant':
                pred = np.full_like(y,model)
            else:
                pred = predict(model,features(x,a,b))
            err = pred-y
            out.writerow([seed,arm,a,b,shared,cost,np.mean(err**2),np.abs(err).mean(),sample_s,perf_counter()-clock,audit])
