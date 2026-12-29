import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R61.run import np,train,policies,episodes,LAWS,table,score,ERRORS


def past(h,k,width):
    end = np.arange(h.shape[1])
    start = np.maximum(0,end-width)
    def sums(a):
        c = np.pad(a.cumsum(1),((0,0),(1,0)))
        return c[:,end]-c[:,start]
    return sums((h*h-k*k)//4),sums(h*(h-1)//2)


def choose(h,k,threshold,width):
    num,den = past(h,k,width)
    return np.where((den==0)|(np.arange(h.shape[1])<128),2,(num>=threshold*den).astype(int))


def profile(tab,paths,models,law):
    a,b = models['learned'],models['plugin']
    grid = ERRORS if law=='persistent' else [ERRORS.mean()]
    def value(q):
        return np.mean([score(tab,paths,e,q) for e in grid])
    ra,rb = value(a),value(b)
    blend = value({key:(a[key]+b[key])/2 for key in paths})
    curvature = 2*(ra+rb)-4*blend
    assert curvature>=-1e-14
    check = value({key:.25*a[key]+.75*b[key] for key in paths})
    assert abs(check-(.25*ra+.75*rb-.1875*curvature))<1e-13
    return np.array([ra,rb,blend])


def trial(seed,tab,paths):
    start = perf_counter()
    models,threshold = train(seed,paths)
    cost = perf_counter()-start
    for j,law in enumerate(LAWS):
        h,k = episodes(np.random.default_rng([seed,63,j]),law,(128,512))
        start = perf_counter()
        decisions = [choose(h,k,threshold,w) for w in (128,512)]
        elapsed = perf_counter()-start
        losses = profile(tab,paths,models,law)
        for width,idx in zip((128,512),decisions):
            yield (seed,law,width,threshold,*np.bincount(idx.ravel(),minlength=3),*losses,
                   losses[idx].mean(),512*8192,cost,elapsed)


if __name__=='__main__':
    tab = dict(table(32,8192,8))
    paths = policies()['fixed8']
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed law width threshold n_learned n_plugin n_blend learned plugin blend selected reads fit_s reuse_s'.split())
        for seed in range(6300,6332):
            out.writerows(trial(seed,tab,paths))
