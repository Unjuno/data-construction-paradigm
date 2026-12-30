import csv
import sys
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R09.run import np, simulate, diff


def features(q,v,mode):
    left = np.roll(q,1,1)-q
    right = np.roll(q,-1,1)-q
    cols = [v,left,right]
    if mode == 'cubic':
        cols += [left**3,right**3]
    elif mode == "bounded":
        cols += [d/np.hypot(1, d) for d in (left, right)]
    elif callable(mode):
        cols += [mode(left), mode(right)]
    return np.stack(cols,axis=-1)


def fit(x,y,mode):
    q,v = np.split(x,2,1)
    z = features(q,v,mode)
    z = z.reshape(-1,z.shape[-1])
    return np.linalg.solve(z.T@z+.001*np.eye(z.shape[1]),z.T@y.ravel())


def rollout(x,n,mode,w=None):
    q,v,h = np.split(x.copy(),3,1)
    for _ in range(n):
        h += .1*(np.roll(h,1,1)+np.roll(h,-1,1)-2*h)
        if mode == 'passive':
            continue
        v = features(q,v,mode)@w
        q += .2*v
        h += .5*(.94**-2-1)*v**2
    return diff(h)


def trial(seed,modes):
    start = perf_counter()
    x = np.random.default_rng(seed).normal(size=(1536,24))
    assert len(np.unique(x,axis=0))==1536
    train,test = x[:1024],x[1024:]
    y = simulate(train,steps=1)[1]
    gen = perf_counter()-start
    models = {'passive':(None,0),'spring':(.94*np.array([1.,.2,.2]),0)}
    for m in modes:
        start = perf_counter()
        w = fit(train[:,:16],y,m)
        models[m] = w,perf_counter()-start
    for n in (1,6,24):
        start = perf_counter()
        truth = diff(simulate(test,steps=n)[0])
        ref = perf_counter()-start
        for mode,(w,cost) in models.items():
            start = perf_counter()
            pred = rollout(test,n,mode,w)
            elapsed = perf_counter()-start
            start = perf_counter()
            mse = np.mean((pred-truth)**2)
            yield seed,f'{mode}_{n}',mse,gen,cost,elapsed,ref,perf_counter()-start


def run(path,seeds,modes):
    with open(path,'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed method error generation_s fit_s inference_s reference_s scoring_s'.split())
        for s in seeds:
            out.writerows(trial(s,modes))


if __name__=='__main__':
    run(sys.argv[1],range(1200,1208),['linear','cubic'])
