import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R105.run import np,design,sample,hits,test,fit,predict,SIZES,reference

ARMS = ('full','blind','decay','permuted')


def features(x,arm):
    a = design(x,arm)
    if arm in ('decay','permuted'):
        a[:,2::4] = 0
    return a


def generate(seed):
    rng = np.random.default_rng(seed)
    for L in SIZES:
        x,p,o,_ = sample(rng,L,8192)
        yield x,hits(rng,L,p,o).astype(float)


def train(seed):
    start = perf_counter()
    rows = list(generate(seed))
    elapsed = perf_counter()-start
    for n in (2048,8192):
        x = np.vstack([a[:n] for a,y in rows])
        y = np.concatenate([b[:n] for a,b in rows])
        for arm in ARMS:
            clock = perf_counter()
            a = x.copy()
            if arm=='permuted':
                rng = np.random.default_rng([seed,n])
                for col in a[:,1].reshape(len(SIZES),n):
                    rng.shuffle(col)
                assert np.any(a[:,1]!=x[:,1])
            model = fit(features(a,arm),y)
            yield seed,n,arm,model,elapsed,perf_counter()-clock


if __name__=='__main__':
    locked = [r for seed in range(10600,10632) for r in train(seed)]
    start = perf_counter()
    _,t = reference(24)
    audit = perf_counter()-start
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n arm mse mae bias train_s fit_s test_s predict_s reference_s'.split())
        for seed,n,arm,model,elapsed,cost in locked:
            if n==2048 and arm=='full':
                clock = perf_counter()
                x,y = test(seed,24,t)
                sample_s = perf_counter()-clock
            clock = perf_counter()
            pred = predict(model,features(x,arm))
            took = perf_counter()-clock
            err = pred-y
            out.writerow([seed,n,arm,np.mean(err**2),np.abs(err).mean(),err.mean(),
                          elapsed,cost,sample_s,took,audit])
