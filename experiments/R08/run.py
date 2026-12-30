import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from R06.run import run, observe, features, train, probe, np


def maps():
    a = observe(np.eye(24))['velocity']
    q, r = np.linalg.qr(a,mode='complete')
    b = q[:,8:16] @ r[:8]
    np.testing.assert_allclose(a.T@b,0,atol=1e-12)
    axes = dict(kinetic=a, half=(a+b)/np.sqrt(2), orthogonal=b)
    for c in axes.values():
        np.testing.assert_allclose(a.T@a,c.T@c,atol=1e-12)
    return axes,q[:,:8]


def trial(seed):
    axes,basis = maps()
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(1600,24))
    assert len(np.unique(x,axis=0))==1600
    v = observe(x)['velocity']
    np.testing.assert_allclose(x@axes['kinetic'],v,atol=1e-12)
    w = rng.normal(size=(24,32))/np.sqrt(24)
    head = rng.normal(size=(32,8))/np.sqrt(32)
    batches = rng.integers(1024,size=(200,64))
    enc = dict(random=w)
    for name,c in axes.items():
        y = .5*(x[:1024]@c)**2
        enc[name] = train(x[:1024],(y-y.mean(0))/y.std(0),w,head,batches)
    for name,fitted in enc.items():
        fraction = np.sum((basis.T@fitted)**2)/np.sum(fitted**2)
        yield seed,name,'weight_fraction',0,fraction
        for n in (16,64):
            yield seed,name,'velocity',n,probe(features(x[1024:],fitted),v[1024:],n)


if __name__ == '__main__':
    run(sys.argv[1],range(800,824),trial)
