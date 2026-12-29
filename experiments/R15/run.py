import csv
import sys
from time import perf_counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from R12.run import np, fit, features, rollout, diff, simulate


def transform(kind, scale):
    def apply(d):
        z = scale*d
        if kind == 'sin':
            return np.sin(z)
        if kind == 'gauss':
            return z*np.exp(-z*z)
        if kind == 'atan':
            return np.arctan(z)
        if kind == 'ratio':
            return z/(1+np.abs(z))
        raise ValueError(kind)
    return apply


def search(rng, x, y):
    start = perf_counter()
    candidates = []
    q,v = np.split(x[1024:],2,1)
    for kind in rng.permutation(['sin','gauss','atan','ratio']*3):
        scale = np.exp(rng.uniform(np.log(.2),np.log(3)))
        mode = transform(kind,scale)
        w = fit(x[:1024],y[:1024],mode)
        loss = np.mean((features(q,v,mode)@w-y[1024:])**2)
        candidates.append((kind,scale,loss,mode,w))
    best = min(range(12),key=lambda j:candidates[j][2])
    return candidates,best,perf_counter()-start


def trial(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(1792,24))
    train = x[:1280,:16]
    y = simulate(x[:1280],steps=1)[1]
    pool,best,cost = search(rng,train,y)
    models = dict(selected=pool[best][3:],random=pool[0][3:],
                  spring=('spring',.94*np.array([1,.2,.2])))
    for mode in ('linear','bounded'):
        models[mode] = mode,fit(train[:1024],y[:1024],mode)
    for scale in (1,4):
        test = x[1280:].copy()
        test[:,:16] *= scale
        assert len(np.unique(np.vstack((train,test[:,:16])),axis=0))==1792
        truth = diff(simulate(test,steps=24)[0])
        for name,(mode,w) in models.items():
            with np.errstate(over='ignore', invalid='ignore'):
                pred = rollout(test,24,mode,w)
                raw = np.sum((pred-truth)**2)/np.sum(truth**2)
            score = min(raw,1) if np.isfinite(raw) else 1
            yield [seed,f'{name}_{scale}',score,raw,(~np.isfinite(pred)).any(1).sum(),
                   best,cost] + [a for row in pool for a in row[:3]]


if __name__ == '__main__':
    with open(sys.argv[1],'x') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('seed method error raw bad_scenes best search_s'.split()+
                        [f'{k}_{j}' for j in range(12) for k in ('kind','scale','loss')])
        for seed in range(1500,1516):
            writer.writerows(trial(seed))
