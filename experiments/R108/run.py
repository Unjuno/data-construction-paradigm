import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R107.run import np,GRID,features,train,test,fit,predict,reference

ARMS = ('grid','learn','fixed','hand','shuffle')


def exponent(x,rng=None):
    z,_,r = x.T
    if rng is not None:
        r = rng.permutation(r)
    sizes = np.unique(r)
    sd = [z[r==s].std() for s in sizes]
    return np.polyfit(np.log(sizes),np.log(sd),1)[0]


def choose(x,y,arm,seed):
    n = 6144
    clock = perf_counter()
    if arm in ('learn','shuffle'):
        rng = np.random.default_rng([seed,108]) if arm=='shuffle' else None
        initial = exponent(x[:n],rng)
        final = exponent(x,rng)
    else:
        initial = final = 1.
    feature_s = perf_counter()-clock
    clock = perf_counter()
    if arm=='hand':
        return 1.,1.,1.,feature_s,0.
    grid = GRID if arm=='grid' else [(initial,b) for b in (0,.5,1,1.5,2)]
    losses = []
    for a,b in grid:
        u = features(x,a,b)
        model = fit(u[:n],y[:n])
        losses.append(np.mean((predict(model,u[n:])-y[n:])**2))
    a,b = grid[np.argmin(losses)]
    return a,a if arm=='grid' else final,b,feature_s,perf_counter()-clock


def lock(seed):
    clock = perf_counter()
    x,y = train(seed)
    shared = perf_counter()-clock
    for arm in ARMS:
        first,a,b,feature_s,search_s = choose(x,y,arm,seed)
        clock = perf_counter()
        model = fit(features(x,a,b),y)
        yield seed,arm,first,a,b,shared,feature_s,search_s,perf_counter()-clock,model


if __name__=='__main__':
    rows = [r for seed in range(10800,10832) for r in lock(seed)]
    start = perf_counter()
    _,t = reference(28)
    audit = perf_counter()-start
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm first a b train_s feature_s search_s fit_s mse mae test_s predict_s audit_s'.split())
        for *stats,model in rows:
            seed,arm,_,a,b = stats[:5]
            if arm=='grid':
                clock = perf_counter()
                x,y = test(seed,28,t)
                sample_s = perf_counter()-clock
            clock = perf_counter()
            err = predict(model,features(x,a,b))-y
            out.writerow([*stats,np.mean(err**2),np.abs(err).mean(),sample_s,perf_counter()-clock,audit])
