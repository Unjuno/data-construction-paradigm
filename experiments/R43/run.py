from pathlib import Path
from time import perf_counter
import sys
import csv
from scipy.stats import binom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R42.run import np,targets,partitions,phases,SENSOR,sample,views,select,readouts

BUDGET = 64*(SENSOR+16*1024)
REPEATS = [1,2,4,8,16,32,64,128]


def expected(mass,t,n,r):
    # Conditional calibration label variance includes within-world outcome noise.
    p = mass.mean(1)
    def moments(m):
        w = m/m.sum(1)[:,None]
        mu = w@t
        return mu,(w*(t-mu[:,None])**2).sum(1),w@(t*(1-t))/r
    mu,v,noise = moments(mass)
    outside,u,other = moments(1-mass)
    k = np.arange(1,n+1)[:,None]
    est = (v+noise)*(binom.pmf(k,n,p)/k).sum(0)
    empty = (1-p)**n*((outside-mu)**2+(u+other)/n)
    return p@(v+est+empty)/t.var()


def trial(seed,masks):
    start = perf_counter()
    x,_,z = views(seed,.1)
    i = select(x,z,masks)[0]
    cost = perf_counter()-start
    v = masks[i]
    rng = np.random.default_rng([seed,43])
    ids,obs = sample(rng,(256,BUDGET//(SENSOR+1024)))
    t = targets()['terminal']
    mass = phases(.1)
    coarse = np.stack((1-v,v))@mass
    hits = np.zeros_like(ids)
    prev = 0
    for r in REPEATS:
        n = BUDGET//(SENSOR+1024*r)
        hits[:,:n] += rng.binomial(r-prev,t[ids[:,:n]])
        prev = r
        pred = readouts(obs[:,:n],hits[:,:n]/r,v,v)
        for name,m in [('coarse',coarse),('full',mass),('learned',None)]:
            err = (mass*(pred[name][:,:,None]-t)**2).sum((1,2))/32/t.var()
            ref = expected(m,t,n,r) if m is not None else ''
            yield seed,2*(i+1),r,n,n*(SENSOR+1024*r),name,err.mean(),err.std(ddof=1),ref,cost


if __name__=='__main__':
    masks = partitions()
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed mask repeats worlds cost method mean sd expected selection_s'.split())
        for seed in range(4300,4332):
            out.writerows(trial(seed,masks))
