import sys
import csv
from pathlib import Path
from time import perf_counter
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R95.run import np,table


@lru_cache(None)
def joint(b):
    return np.concatenate([table(b,name) for name in ('mixture','beta')],axis=2)


def evidence(rng,b,n,rate,beta):
    shape = len(rate),n
    p = .5+rng.integers(-4,5,shape)/64
    present = (rng.binomial(2,p[:,:,None,None],size=(*shape,b,4))==1).any(3)
    sign = rng.integers(2,size=shape)
    if beta:
        theta = rng.beta(3*rate[:,None],3*(1-rate[:,None]),size=shape)
        flip = rng.random(present.shape)<theta[:,:,None]
    else:
        shared = rng.random(shape)<.25
        flip = rng.random(present.shape)<rate[:,None,None]
        flip = np.where(shared[:,:,None],flip[:,:,:1],flip)
    pos = present & (sign[:,:,None]^flip).astype(bool)
    return joint(b)[present.sum(2),pos.sum(2)].prod(1)


def choose(prefix):
    return prefix[:,2:].sum(1)>prefix[:,:2].sum(1)


def predict(x):
    return x@np.array([.05,.5,.05,.5])/x.sum(1)


def trial(seed,beta):
    rng = np.random.default_rng([seed,int(beta)])
    rate = np.repeat([.05,.5],1024)
    prefix = evidence(rng,8,2,rate,beta)
    branch = choose(prefix)
    random = rng.random(len(rate))<.5
    four = evidence(rng,4,6,rate,beta)
    eight = evidence(rng,8,3,rate,beta)
    fixed = four*evidence(rng,4,4,rate,beta)
    for name,x,w in [('four',fixed,10),('eight',prefix*eight,5),
                     ('adaptive',prefix*np.where(branch[:,None],four,eight),5+3*branch.mean()),
                     ('random',prefix*np.where(random[:,None],four,eight),5+3*random.mean())]:
        loss = (predict(x)-rate)**2
        yield name,w,40-w,branch.mean(),*loss.reshape(2,-1).mean(1)


if __name__=='__main__':
    bank = np.genfromtxt(Path(__file__).parents[1]/'R91/search.csv',delimiter=',',names=True)
    row, = bank[bank['selected']==1]
    weight = row['target']/row['variance']
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed beta arm worlds resets adaptive_four low high gap shared_s'.split())
        for seed in range(9600,9632):
            for beta in (False,True):
                start = perf_counter()
                rows = list(trial(seed,beta))
                elapsed = perf_counter()-start
                for r in rows:
                    out.writerow([seed,int(beta),*r,weight*np.mean(r[-2:]),elapsed])
