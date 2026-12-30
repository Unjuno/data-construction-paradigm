import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R282.run import F,population,np,AGREE,REDRAW,evidence


def channel(p,a,b):
    return (b*p+(a-b)*(REDRAW.T@p+p@REDRAW)
            +(1-2*a+b)*(REDRAW.T@p@REDRAW))


def moments(p):
    z = AGREE-.5
    return np.array([((p@z).sum()+(z@p).sum())/2,z@p@z])


def estimate(source,obs):
    a,b = moments(obs)/moments(source.mean(0))
    a = np.clip(a,0,1)
    return a,np.clip(b,max(0,2*a-1),a)


def train(seed,p):
    rng = np.random.default_rng(seed)
    obs = np.stack([rng.multinomial(65536,q.ravel()) for q in p]).reshape(2,4,4)
    est = (obs+obs.transpose(0,2,1))/131072
    route = evidence(est).clip(min=0).sum(2).argmax(1)
    return est,route


def trial():
    clean = population(F(0))
    noise = population(F(1))
    start = perf_counter()
    locked = [(seed,*train(seed,clean)) for seed in range(29328,29456)]
    fit = perf_counter()-start
    for k in (40,65):
        a = 1-k/100
        for shared in (0,1):
            b = a if shared else a*a
            target = a*clean+(1-a)*noise if shared else population(F(k,100))
            np.testing.assert_allclose(channel(clean,a,b),target,atol=1e-14,rtol=0)
            np.testing.assert_allclose(estimate(clean,target.mean(0)),[a,b],atol=1e-14,rtol=0)
            truth = evidence(target)
            for seed,est,route in locked:
                start = perf_counter()
                rng = np.random.default_rng([seed,k,shared])
                obs = rng.multinomial(512,target.mean(0).ravel()).reshape(4,4)/512
                u,v = estimate(est,obs)
                updated = evidence(channel(est,u,v))>0
                cost = perf_counter()-start
                idx = np.arange(4),route
                rules = [updated]+[evidence(channel(est,x,y))>0 for x,y in ((u,u*u),(1,1),(a,b))]
                scores = [truth[idx][rule[idx]].sum() for rule in rules]
                yield [seed,k,shared,u,v,*scores,fit,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rate shared retention joint_est paired marginal frozen true_mask train_s cal_s'.split())
        out.writerows(trial())
