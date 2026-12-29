from pathlib import Path
from time import perf_counter
import csv
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R147.run import np,sample,PERM
from R146.run import channels,population

SIZES = (1,8,64,256)


def classify(seed):
    start = perf_counter()
    x = sample(seed,12)[0]
    p = (1+np.bincount(x.ravel(),minlength=27))/(x.size+27)
    q = p[PERM].mean(0)
    np.testing.assert_allclose([p.sum(),q.sum()],1,atol=1e-14)
    return np.log(p/q),perf_counter()-start


def batches(seed,score,probs):
    rates = []
    for s,p in enumerate(probs):
        rng = np.random.default_rng([148,seed,s])
        idx = rng.choice(27,p=p,size=(4096,256))
        total = score[idx].cumsum(1)
        rates.append((total[:,np.array(SIZES)-1]>0).mean(0))
    return np.array(rates).T


def trial():
    src = [classify(seed) for seed in range(14700,14732)]
    v = channels(population(32))
    probs = np.stack([v[name].mean(0) for name in ('aligned','scrambled')])
    np.testing.assert_allclose(probs.sum(1),1,atol=1e-14)
    locked = []
    for seed,(score,cost) in enumerate(src,14700):
        clock = perf_counter()
        rates = batches(seed,score,probs)
        exact = probs@(score>0)
        assert abs(exact-rates[0]).max()<.05
        locked.append((seed,rates,exact,cost,perf_counter()-clock))
    old = np.genfromtxt(root/'R147/invariant.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    for seed,rates,exact,cost,elapsed in locked:
        r = old[old['seed']==seed]
        a,b = [r['mse'][r['arm']==name] for name in ('ordinary','invariant')]
        assert (r['sensor'][:2]==['aligned','scrambled']).all()
        for n,u in zip(SIZES,rates):
            yield [seed,n,6*n,*u,*exact,(a*u+b*(1-u)).mean(),min(a.mean(),b.mean()),
                   (a+b).mean()/2,(a[0]+b[1])/2,cost,elapsed]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n calibration_steps ordinary_clean ordinary_scrambled exact1_clean exact1_scrambled routed fixed random informed setup_s simulation_s'.split())
        out.writerows(trial())
