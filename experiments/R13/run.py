import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R12.run import np, simulate, diff, fit, rollout


def trial(seed,modes):
    x = np.random.default_rng(seed).normal(size=(1536,24))
    y = simulate(x[:1024],steps=1)[1]
    weights = {m:fit(x[:1024,:16],y,m) for m in modes}
    weights['spring'] = .94*np.array([1,.2,.2])
    for scale in (1,2,4):
        test = x[1024:].copy()
        test[:,:16] *= scale
        assert len(np.unique(np.vstack([x[:1024],test]),axis=0))==1536
        truth = diff(simulate(test,steps=24)[0])
        assert np.isfinite(truth).all()
        for mode,w in weights.items():
            with np.errstate(over='ignore',invalid='ignore'):
                pred = rollout(test,24,mode,w)
                err = (pred-truth)**2
                raw = err.sum()/(truth**2).sum()
                scene = err.sum(1)/(truth**2).sum(1)
            bad = ~np.isfinite(pred)
            score = min(1,raw) if np.isfinite(raw) else 1
            median = np.median(np.where(np.isfinite(scene),scene,np.inf))
            yield seed,f'{mode}_{scale}',score,raw,bad.sum(),bad.any(1).sum(),median


def run(path,seeds,modes):
    with open(path,'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed method error raw bad_elements bad_scenes median'.split())
        for s in seeds:
            out.writerows(trial(s,modes))


if __name__=='__main__':
    run(sys.argv[1],range(1300,1324),['linear','cubic'])
