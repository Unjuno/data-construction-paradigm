import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R109.run import np,features,fit,predict,reference,posterior,hits,sample,SIZES
from R110.run import design as prior

ARMS = ('raw','shrink','learn','total','constant','oracle')


def observe(rng,L,n,draw=None):
    k = rng.integers(-4,5,n)
    o = rng.choice([-1,1],n)
    p = .5+k/(8*L)
    pairs = rng.binomial(2,p[:,None],size=(n,128)) if draw is None else draw(rng,p)
    halves = pairs.reshape(-1,2,64).mean(2)-1
    z = halves.mean(1)
    np.testing.assert_array_equal(z,pairs.mean(1)-1)
    x = np.column_stack((z,np.where((pairs==1).any(1),o,0),np.full(n,1/L)))
    return x,p,o,k,halves


def moments(h):
    s = h.prod(1).mean()
    noise = ((h[:,0]-h[:,1])**2).mean()/4
    assert abs(s+noise-(h.mean(1)**2).mean())<1e-14
    return s,noise,s+noise


def estimate(m):
    m = np.asarray(m)
    coef = np.polyfit(np.log(SIZES),np.log(np.maximum(m,1e-8)),1)
    return np.mean(m[:,0]*np.square(SIZES)),coef,int((m<1e-8).sum())


def train(seed,draw=None):
    rng = np.random.default_rng(seed)
    xs,ys,ms = [],[],[]
    for L in SIZES:
        x,p,o,k,h = observe(rng,L,2048,draw)
        xs.append(x)
        ys.append(hits(rng,L,p,o))
        ms.append(moments(h))
    return np.vstack(xs),np.concatenate(ys).astype(float),estimate(ms)


def design(x,arm,params):
    c,coef,_ = params
    if arm in ('raw','shrink'):
        return prior(x,arm,c)
    s,n,total = np.exp(coef[1,None,:]-np.log(x[:,2:])*coef[0,None,:]).T
    x = x.copy()
    x[:,0] *= np.sqrt(s)/(s+n) if arm=='learn' else 1/np.sqrt(total)
    return features(x,0,1)


def lock(seed):
    clock = perf_counter()
    x,y,params = train(seed)
    shared = perf_counter()-clock
    for arm in ARMS:
        clock = perf_counter()
        model = fit(design(x,arm,params),y) if arm in ARMS[:4] else y.mean()
        yield seed,arm,params,shared,perf_counter()-clock,model

if __name__=='__main__':
    rows = [r for seed in range(11100,11132) for r in lock(seed)]
    start = perf_counter()
    p,t = reference(32)
    tab = posterior(p,t)
    audit = perf_counter()-start
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm c s n total clipped train_s fit_s mse mae test_s predict_s audit_s'.split())
        for seed,arm,c,shared,cost,model in rows:
            if arm=="raw":
                clock = perf_counter()
                x,_,o,k = sample(np.random.default_rng([seed,1]),32,4096)
                y = t[(o<0).astype(int),k+4]
                sample_s = perf_counter()-clock
            clock = perf_counter()
            if arm=='oracle':
                pred = tab[((x[:,0]+1)*128).astype(int),np.where(x[:,1]==0,2,x[:,1]<0)]
            elif arm=='constant':
                pred = np.full_like(y,model)
            else:
                pred = predict(model,design(x,arm,c))
            err = pred-y
            out.writerow([seed,arm,c[0],*c[1][0],c[2],shared,cost,np.mean(err**2),np.abs(err).mean(),sample_s,perf_counter()-clock,audit])
