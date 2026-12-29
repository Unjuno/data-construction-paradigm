from pathlib import Path
from time import perf_counter
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R150.run import np,lock,deploy,simulate,PERM,expit,infer,references
from R136.run import hits
from scipy.optimize import lsq_linear


def source(seed,L=12,n=4096):
    rng = np.random.default_rng([151,seed,L,1])
    k = rng.integers(-4,5,n)
    p = .5+k/(8*L)
    o = rng.choice([-1,1],n)
    mode = rng.integers(2,size=n)
    x = simulate(rng,p,mode,16)
    z = PERM[rng.integers(6,size=x.shape),x]
    base = np.column_stack([np.ones(n),np.full(n,1/L),o/L])
    return (x,z),base,hits(np.random.default_rng([151,seed,L,2]),L,p,o,mode)


def signals(pair,score,views,base):
    for x in views:
        a,b = [infer(x,base,r[2],r[3]) for r in pair]
        yield a,b,expit(score[x].sum(1))


def solve(X,y):
    result = lsq_linear(X,y,bounds=(0,1),method='bvls')
    assert result.success
    col = X.sum(1)
    fixed = np.clip((col@y)/(col@col),0,1)
    return *result.x,fixed


def fit_blend(rows,y):
    X = np.vstack([np.column_stack([(1-w)*(a-b),w*(a-b)]) for a,b,w in rows])
    return solve(X,np.concatenate([y-b for a,b,w in rows]))


def prepare():
    clock = perf_counter()
    models = lock()
    setup = perf_counter()-clock
    for seed,pair,score in models:
        start = perf_counter()
        x,base,y = source(seed)
        rows = list(signals(pair,score,x,base))
        mid = perf_counter()
        coeff = fit_blend(rows,y)
        yield seed,pair,score,coeff,setup,mid-start,perf_counter()-mid


def trial():
    locked = list(prepare())
    for seed,pair,score,(u,v,fixed),setup,training,fit in locked:
        start = perf_counter()
        x,base,(k,o,mode) = deploy(seed,151)
        for s,(a,b,w) in enumerate(signals(pair,score,x,base)):
            pred = [b+z*(a-b) for z in ((1-w)*u+w*v,fixed,.5,w,1.-s)]
            y = references(32)[k+4,(o<0).astype(int),mode]
            yield [seed,s,u,v,fixed,*np.mean((np.array(pred)-y)**2,axis=1),
                   setup,training,fit,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed scrambled c0 c1 constant fitted fixed equal reused known setup_s training_s fit_s test_s'.split())
        out.writerows(trial())
