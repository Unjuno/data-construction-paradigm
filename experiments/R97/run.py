import csv
import sys
from pathlib import Path
from time import perf_counter
from itertools import combinations_with_replacement
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R96.run import np,joint,evidence,predict
from R92.run import source


def normalized(x):
    return x/x.sum(1,keepdims=True)


def key(w):
    return tuple(np.round(w,12))


def prefixes():
    table = joint(4)
    types = [table[h,u] for h in range(5) for u in range(h//2+1)]
    ids = list(combinations_with_replacement(range(len(types)),4))
    return normalized(np.array(types)[ids].prod(1))


def risks(w,v):
    # Importance ratio cancels one factor of the posterior denominator.
    z = normalized(v)
    low = w[:,::2]@z[:,::2].T
    high = w[:,1::2]@z[:,1::2].T
    return 4*.45**2*(low*high/(low+high)).mean(1)


def plan(seed):
    rng = np.random.default_rng(seed)
    rate = np.repeat([.05,.5],4096)
    w = prefixes()
    scores = []
    for b in (4,8):
        v = np.vstack([evidence(rng,b,24//b,rate,beta) for beta in (False,True)])
        scores.append(risks(w,v))
    actions = {}
    for x,choose in zip(w,scores[0]<=scores[1]):
        assert actions.setdefault(key(x),choose)==choose
    return actions


def trial(seed,beta,actions):
    rng = np.random.default_rng([seed,int(beta)])
    rate = np.repeat([.05,.5],1024)
    prefix = evidence(rng,4,4,rate,beta)
    start = perf_counter()
    choose = np.array([actions[key(x)] for x in normalized(prefix)])
    lookup = perf_counter()-start
    random = rng.random(len(rate))<.5
    four = evidence(rng,4,6,rate,beta)
    eight = evidence(rng,8,3,rate,beta)
    for name,mask in [('four',np.ones(len(rate),bool)),('eight',np.zeros(len(rate),bool)),
                      ('adaptive',choose),('random',random)]:
        x = prefix*np.where(mask[:,None],four,eight)
        loss = (predict(x)-rate)**2
        w = 7+3*mask.mean()
        yield name,w,40-w,mask.mean(),lookup,*loss.reshape(2,-1).mean(1)


if __name__=='__main__':
    row = source()
    weight = row['target']/row['variance']
    start = perf_counter()
    actions = plan(9799)
    planning = perf_counter()-start
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed beta arm worlds resets four_share lookup_s low high gap planning_s shared_s'.split())
        for seed in range(9700,9732):
            for beta in (False,True):
                start = perf_counter()
                rows = list(trial(seed,beta,actions))
                elapsed = perf_counter()-start
                for r in rows:
                    out.writerow([seed,int(beta),*r,weight*np.mean(r[-2:]),planning,elapsed])
