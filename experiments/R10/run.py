import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R09.run import np, run, simulate, diff, fit


def compare(seed, alternatives):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(1568,24))
    assert len(np.unique(x,axis=0))==1568
    h,v,_ = simulate(x)
    w = rng.normal(size=(24,64))/np.sqrt(24)
    a = rng.normal(size=(64,16))/8
    batches = rng.integers(1024,size=(400,64))
    v = v[:1024]
    labels = dict(heat=None,joint=v)
    labels.update(alternatives(rng,x[:1024],v))
    errors = {}
    for name,aux in labels.items():
        y = np.c_[h[:1024],v if aux is None else aux]
        b,c = fit(x[:1024],y,w,a,batches,np.repeat([1,int(aux is not None)],8))
        pred = diff(np.maximum(x[-512:]@b,0)@c[:,:8])
        errors[name] = np.mean((pred-diff(h[-512:]))**2)
    return errors


def trial(seed):
    return compare(seed,lambda rng,x,v:dict(shuffled=rng.permutation(v)))


if __name__ == '__main__':
    run(sys.argv[1],range(1000,1024),trial)
