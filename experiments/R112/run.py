import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R111.run import np,design,moments,estimate,fit,predict,reference,hits,SIZES


def sample(rng,L,n,rate):
    k = rng.integers(-4,5,n)
    o = rng.choice([-1,1],n)
    p = .5+k/(8*L)
    pairs = rng.binomial(2,p[:,None],size=(n,128))
    copy = rng.random((n,64))<rate
    pairs[:,64:] = np.where(copy,pairs[:,:64],pairs[:,64:])
    x = np.column_stack((pairs.mean(1)-1,np.where((pairs==1).any(1),o,0),np.full(n,1/L)))
    return x,p,o,k,pairs,copy.sum()


def partitions(pairs):
    return (pairs.reshape(-1,2,64).mean(2)-1,pairs.reshape(-1,64,2).mean(1)-1)


def lock(seed,rate):
    clock = perf_counter()
    rng = np.random.default_rng(seed)
    xs,ys,ms = [],[],[]
    copies = 0
    for L in SIZES:
        x,p,o,k,pairs,count = sample(rng,L,2048,rate)
        copies += count
        halves = partitions(pairs)
        for h in halves:
            np.testing.assert_array_equal(h.mean(1),x[:,0])
        ms.append([moments(h) for h in halves])
        xs.append(x)
        ys.append(hits(rng,L,p,o))
    x,y = np.vstack(xs),np.concatenate(ys).astype(float)
    shared = perf_counter()-clock
    for i,name in enumerate(('contiguous','parity','raw','constant')):
        start = perf_counter()
        params = estimate(np.array(ms)[:,i%2])
        arm = 'learn' if i<2 else name
        model = fit(design(x,arm,params),y) if i<3 else y.mean()
        yield seed,rate,name,arm,params,model,copies,shared,perf_counter()-start


if __name__=='__main__':
    rows = [r for s in range(11200,11232) for rate in (0,.5,1) for r in lock(s,rate)]
    start = perf_counter()
    _,t = reference(32)
    audit = perf_counter()-start
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rate name slope noise clipped train_copies test_copies mse mae shared_s fit_s test_s pred_s audit_s'.split())
        for seed,rate,name,arm,params,model,copies,shared,cost in rows:
            if name=='contiguous':
                clock = perf_counter()
                x,_,o,k,_,count = sample(np.random.default_rng([seed,1]),32,4096,rate)
                y = t[(o<0).astype(int),k+4]
                test_s = perf_counter()-clock
            clock = perf_counter()
            pred = predict(model,design(x,arm,params)) if name!='constant' else model
            err = pred-y
            out.writerow([seed,rate,name,*params[1][0,:2],params[2],copies,count,
                          np.mean(err**2),np.abs(err).mean(),shared,cost,test_s,perf_counter()-clock,audit])
