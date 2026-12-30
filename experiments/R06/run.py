import csv
import sys
from time import perf_counter
import numpy as np


def lap(x):
    return np.roll(x, 1, 1) + np.roll(x, -1, 1) - 2*x


def observe(x, steps=6):
    q, v, h = np.split(x.copy(), 3, axis=1)
    for _ in range(steps):
        u = v + .2*lap(q)
        v = .94*u
        h += .1*lap(h) + .5*(u*u-v*v)
        q += .2*v
    return dict(position=q, velocity=v, heat=h, strain=np.roll(q,-1,1)-q,
                kinetic=.5*v*v, sign=np.sign(v))


def features(x, w):
    return np.maximum(x @ w, 0)


def train(x, y, w, head, batches):
    for idx in batches:
        z = features(x[idx], w)
        error = (z @ head - y[idx])/len(idx)
        w = w - .04*x[idx].T @ ((error @ head.T)*(z > 0))
        head = head - .04*z.T @ error
    return w


def probe(z, y, n):
    a = z - z[:n].mean(0)
    b = (y-y[:n].mean(0))/y[:n].std(0).clip(min=.1)
    fit = np.linalg.solve(a[:n].T @ a[:n]+np.eye(a.shape[1]), a[:n].T @ b[:n])
    return np.mean((a[64:] @ fit-b[64:])**2)


def trial(seed, sources=None, extend=None):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(1600,24))
    assert len(np.unique(x, axis=0)) == len(x)
    obs = observe(x)
    w = rng.normal(size=(24,32))/np.sqrt(24)
    head = rng.normal(size=(32,8))/np.sqrt(32)
    batches = rng.integers(1024, size=(200,64))
    inputs = {k:v[:1024] for k,v in obs.items()}
    if extend is not None:
        extend(inputs, rng)
    inputs['shuffle'] = rng.permutation(inputs['velocity'])
    enc = dict(random=features(x[1024:],w), raw=x[1024:], constant=np.zeros((576,1)))
    for name in sources or inputs:
        y = inputs[name]
        fitted = train(x[:1024], (y-y.mean(0))/y.std(0), w, head, batches)
        enc[name] = features(x[1024:], fitted)
    for name,z in enc.items():
        for target,y in obs.items():
            for n in (16,64):
                yield seed,name,target,n,probe(z,y[1024:],n)


def run(path, seeds, generator):
    start = perf_counter()
    with open(path,'x') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['seed','source','target','shots','mse'])
        for seed in seeds:
            writer.writerows(generator(seed))
    print(path, 'elapsed seconds', perf_counter()-start)


if __name__ == '__main__':
    run(sys.argv[1],range(600,608),trial)
