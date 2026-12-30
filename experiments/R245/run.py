import sys
import csv
from pathlib import Path
from time import perf_counter
from scipy.special import bdtr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R233.run import menu,laws,np


def sensors(seed):
    codes,_ = menu(seed,1)
    unique = {}
    for row in codes:
        unique.setdefault((row[:,None]==row).tobytes(),row)
    assert len(unique)>=64
    return np.eye(4)[list(unique.values())[:64]]


from R244.run import distribution

DIRECT = np.arange(513)//16


def tables(p,maps,priors):
    q = (p@maps)[:,:,1:3].sum(2)
    cdf = bdtr(np.arange(33),32,q[...,None]).reshape(32,6,2,9,33).mean((1,3))
    acc = (1-cdf[:,0]+cdf[:,1])/2
    local,glob = np.diff(cdf,axis=2,prepend=0).transpose(1,0,2)
    for prior in priors:
        mass = distribution(prior*local+(1-prior)*glob,16).clip(min=0)
        yield mass.T@acc/32,mass.mean(0)


def fit(tables):
    value = np.mean([v for v,_ in tables],0)
    prob = np.mean([p for _,p in tables],0)
    return np.where(prob<1e-12,DIRECT,value.argmax(1))


def trial():
    src = [laws(12,r) for r in (.3,.6,.9)]
    locked = []
    for seed in range(24500,24564):
        start = perf_counter()
        maps = sensors(seed)
        data = [pair for p in src for pair in tables(p,maps[:32],(0,.5,1))]
        rules = np.stack([DIRECT,fit(data[1::3]),fit(data)])
        locked.append((seed,maps[32:],rules,perf_counter()-start))
    for rho in (.35,.85):
        p = laws(32,rho)
        for seed,maps,rules,train in locked:
            start = perf_counter()
            priors = (.1,.5,.9)
            for prior,(v,prob) in zip(priors,tables(p,maps,priors)):
                scores = v[np.arange(513),rules].sum(1)
                assert scores.max()<=v.max(1).sum()+1e-12
                yield [rho,seed,prior,*scores,train,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed prior direct balanced varied train_s cumulative_s'.split())
        out.writerows(trial())
