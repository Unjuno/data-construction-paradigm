import csv
import sys
from time import perf_counter
import numpy as np


def diff(h):
    # Physical current divided by conductivity .1
    return h - np.roll(h, -1, 1)


def simulate(x, alpha=.3, steps=6, correction=np.tanh):
    q, v, h = np.split(x.copy(), 3, 1)
    passive = h.copy()
    for _ in range(steps):
        d = -diff(q)
        force = d + alpha*correction(d)
        u = v + .2*(force-np.roll(force, 1, 1))
        v = .94*u
        for field in (h, passive):
            field += .1*(np.roll(field, 1, 1)+np.roll(field, -1, 1)-2*field)
        h += .5*(u*u-v*v)
        q += .2*v
    return h, v, passive


def fit(x, y, w, a, batches, mask=1, frozen=False):
    for i in batches:
        z = np.maximum(x[i]@w, 0)
        e = (z@a-y[i])*mask/len(z)
        if not frozen:
            w = w - .025*x[i].T@((e@a.T)*(z>0))
        a = a - .025*z.T@e
    return w, a


def trial(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(1568,24))
    assert len(np.unique(x,axis=0)) == len(x)
    h,v,p = simulate(x)
    w = rng.normal(size=(24,64))/np.sqrt(24)
    a = rng.normal(size=(64,16))/8
    batches = rng.integers(1024,size=(400,64))
    y = np.c_[h,v][:1024]
    target = diff(h[1024:])
    preds = dict(zero=0, diffusion=diff(p[-512:]), exact=diff(simulate(x[-512:])[0]))
    for name,mask in [('random',None),('heat',[1,0]),('wave',[0,1]),('joint',[1,1])]:
        b,c = (w,a) if mask is None else fit(x[:1024],y,w,a,batches,np.repeat(mask,8))
        if name in ('heat','joint'):
            preds[name] = diff(np.maximum(x[-512:]@b,0)@c[:,:8])
        for frozen in (True,False):
            f,g = fit(x[1024:1056],target[:32],b,np.zeros((64,8)),
                      [slice(None)]*100,frozen=frozen)
            preds[name+('_frozen' if frozen else '_full')] = np.maximum(x[-512:]@f,0)@g
    return {k:np.mean((pred-target[32:])**2) for k,pred in preds.items()}


def run(path,seeds,fn):
    start = perf_counter()
    with open(path,'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['seed','method','error'])
        for s in seeds:
            for k,v in fn(s).items():
                assert np.isfinite(v)
                out.writerow([s,k,v])
    print('seconds including generation, evaluation and CSV',perf_counter()-start)


if __name__ == '__main__':
    run(sys.argv[1],range(900,908),trial)
