import csv
import sys
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R59.run import np,draw,learn,policies,ERRORS,score,table

LAWS = ('persistent','redraw')


def disagreement(h,k):
    pairs = (h*(h-1)//2).sum(axis=-1)
    diff = ((h*h-k*k)//4).sum(axis=-1)
    assert np.all(pairs>0)
    return diff/pairs


def train(seed,paths):
    h,k,y = draw(seed,32768)
    models = learn(h,k,y,paths)
    rate = (h-(2*y-1)*k).sum()/(2*h.sum())
    threshold = .5*(disagreement(h,k)+2*rate*(1-rate))
    return models,threshold


def episodes(rng,law,shape):
    p = .5+rng.integers(-4,5,shape)/256
    h = rng.binomial(8,2*p*(1-p))
    direction = rng.integers(2,size=shape)
    # Independent redraw marginalizes exactly to the mean (R60).
    e = rng.choice(ERRORS,size=shape) if law=='persistent' else ERRORS.mean()
    k = 2*rng.binomial(h,np.where(direction,1-e,e))-h
    return h,k


def risks(tab,paths,models,law):
    grid = ERRORS if law=='persistent' else [ERRORS.mean()]
    return [np.mean([score(tab,paths,e,models[m]) for e in grid])
            for m in ('learned','plugin')]


def trial(seed,tab,paths):
    start = perf_counter()
    models,threshold = train(seed,paths)
    fit = perf_counter()-start
    for j,law in enumerate(LAWS):
        start = perf_counter()
        h,k = episodes(np.random.default_rng([seed,61,j]),law,(128,128))
        locked = [(n,disagreement(h[:,:n],k[:,:n])<threshold) for n in (8,32,128)]
        elapsed = perf_counter()-start
        a,b = risks(tab,paths,models,law)
        for n,choose in locked:
            yield seed,law,n,16*n,threshold,choose.sum(),a,b,np.where(choose,a,b).mean(),fit,elapsed


if __name__=='__main__':
    tab = dict(table(32,8192,8))
    paths = policies()['fixed8']
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed law n reads threshold learned_count learned plugin selected train_s adapt_s'.split())
        for seed in range(6100,6132):
            out.writerows(trial(seed,tab,paths))
