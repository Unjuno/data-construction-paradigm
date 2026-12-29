import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R15.run import search, fit, rollout, simulate, diff, np


def trial(seed, simulator=simulate, controls=()):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(1792,24))
    train = x[:1280,:16]
    y = simulator(x[:1280],steps=1)[1]
    pool,best,cost = search(rng,train,y)
    start = perf_counter()
    hand = fit(train[:1024],y[:1024],'bounded')
    test = x[1280:].copy()
    test[:,:16] *= 4
    assert len(np.unique(np.vstack((train,test[:,:16])),axis=0))==1792
    truth = diff(simulator(test,steps=24)[0])
    rows = []
    for j,(kind,scale,loss,mode,w) in enumerate(pool+[('bounded',1,None,'bounded',hand)]+list(controls)):
        with np.errstate(over='ignore',invalid='ignore'):
            pred = rollout(test,24,mode,w)
            raw = np.sum((pred-truth)**2)/np.sum(truth**2)
        score = min(raw,1) if np.isfinite(raw) else 1
        rows.append([seed,j,kind,scale,loss,int(j==best),score,raw,
                     (~np.isfinite(pred)).any(1).sum()])
    audit = perf_counter()-start
    return [r+[cost,audit] for r in rows]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed index kind scale loss chosen score raw bad_scenes search_s audit_s'.split())
        for seed in range(1600,1648):
            out.writerows(trial(seed))
