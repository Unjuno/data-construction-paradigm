import csv
import sys
from math import comb
from pathlib import Path
from time import perf_counter
from scipy.special import bdtr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R247.run import np,laws,sensors,distribution,DIRECT,joint_mass

EVENTS = (0,2,4,8,12)


def prepare(maps,ps):
    probs,values = [],[]
    for p in ps:
        q = (p@maps)[:,:,1:3].sum(2)
        cdf = bdtr(np.arange(33),32,q[...,None]).reshape(32,6,2,9,33).mean((1,3))
        local,glob = np.diff(cdf,axis=2,prepend=0).transpose(1,0,2)
        for prior in (.1,.9):
            probs.append(prior*local+(1-prior)*glob)
            values.append((1-cdf[:,0]+cdf[:,1])/2)
    h = np.vstack(probs)
    v = np.vstack(values)/len(h)
    total = distribution(h,16)
    return h,v,total


def event(data,t):
    h,v,total = data
    low = h.copy()
    low[:,t+1:] = 0
    p = low.sum(1)
    a,b = [np.fft.rfft(z,n=540) for z in (low,h-low)]
    mass = np.empty((len(h),17,513))
    for s in range(17):
        m = np.fft.irfft(a**s*b**(16-s),n=540)[:,:513]*comb(16,s)
        np.testing.assert_allclose(m.sum(1),comb(16,s)*p**s*(1-p)**(16-s),atol=1e-10,rtol=0)
        mass[:,s] = m
    np.testing.assert_allclose(mass.sum(1),total,atol=1e-10,rtol=0)
    if t==0:
        np.testing.assert_allclose(mass[:2],joint_mass(h[:2]),atol=1e-11,rtol=0)
    assert mass.min()>-1e-11
    flat = mass.reshape(len(h),-1).clip(min=0)
    return flat.T@v,flat.mean(0)


def score(u,rule):
    return u[np.arange(len(rule)),rule].sum()


def trial():
    src = [laws(12,r) for r in (.3,.6,.9)]
    locked = []
    for seed in range(24800,24832):
        start = perf_counter()
        maps = sensors(seed)
        data = prepare(maps[:32],src)
        _,v,total = data
        pooled = total.T@v
        base = np.where(total.mean(0)<1e-12,DIRECT,pooled.argmax(1))
        rules,utility = {},[]
        for t in EVENTS:
            u,mass = event(data,t)
            rules[t] = np.where(mass<1e-12,np.tile(base,17),u.argmax(1))
            utility.append(score(u,rules[t]))
        best = EVENTS[np.argmax(utility)]
        rand = np.random.default_rng(seed).choice(EVENTS)
        locked.append((seed,maps[32:],best,rand,base,rules,utility,score(pooled,base),perf_counter()-start))
    targets = [laws(32,r) for r in (.35,.85)]
    for seed,maps,best,rand,base,rules,utility,ref,cost in locked:
        start = perf_counter()
        data = prepare(maps,targets)
        _,v,total = data
        scores = {t:score(event(data,t)[0],rules[t]) for t in sorted({best,rand,0})}
        yield [seed,best,rand,ref,*utility,score(total.T@v,base),scores[best],scores[0],
               scores[rand],cost,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed best rand ref s0 s2 s4 s8 s12 pooled selected zero random train_s audit_s'.split())
        out.writerows(trial())
