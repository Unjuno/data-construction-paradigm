from pathlib import Path
from time import perf_counter
import sys
import csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R118.run import np,likelihood,weights

MASKS = ((np.arange(1,256)[:,None] >> np.arange(9)) & 1)[:,::-1].astype(float)


def draw(rng,p,rho):
    x = rng.binomial(2,p)
    y = np.where(rng.random(len(p))<rho,x,rng.binomial(2,p))
    return 3*x+y


def views(seed,L,n):
    rng = np.random.default_rng(seed)
    p = .5+rng.integers(-4,5,n)/(8*L)
    rho = .6*rng.integers(2,size=n)
    a,b = draw(rng,p,rho),draw(rng,p,rho)
    return a,b,rng.permutation(b)


def score(a,b):
    joint = np.bincount(9*a+b,minlength=81).reshape(9,9)/len(a)
    cov = joint-np.outer(joint.sum(1),joint.sum(0))
    return ((MASKS@cov)*MASKS).sum(1)


def audit():
    from scipy.stats import binom
    w = weights()
    risks = np.zeros(len(MASKS))
    for k in range(-4,5):
        prob = likelihood(.5+k/256).reshape(2,9)@MASKS.T
        x,y = binom.pmf(np.arange(9)[None,None,:],8,prob[:,:,None])
        np.testing.assert_allclose([x.sum(1),y.sum(1)],1,atol=1e-12,rtol=0)
        risks += w[k+4]*2*(x*y/(x+y)).sum(1)/9
    old = np.genfromtxt(Path(__file__).parents[1]/'R118/linked.csv',delimiter=',',names=True)
    assert abs(risks[equality()]-old['bit'][old['n']==8].mean())<1e-12
    return risks


def equality():
    return np.flatnonzero((MASKS==(1-np.eye(3)).ravel()).all(1)).item()


def search(first,L,n):
    locked = []
    for seed in range(first,first+32):
        clock = perf_counter()
        a,b,c = views(seed,L,n)
        setup = perf_counter()-clock
        for name,v in [('paired',b),('shuffle',c)]:
            start = perf_counter()
            scores = score(a,v)
            choice = scores.argmax()
            locked.append((seed,name,scores,choice,setup,perf_counter()-start))
    return locked


def execute(filename,first,L,n):
    locked = search(first,L,n)
    start = perf_counter()
    risks = audit()
    elapsed = perf_counter()-start
    eq = equality()
    with open(filename,'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm id score chosen equality risk setup_s search_s audit_s'.split())
        for seed,name,scores,choice,setup,cost in locked:
            for i,s in enumerate(scores):
                out.writerow([seed,name,i+1,s,int(i==choice),int(i==eq),risks[i],setup,cost,elapsed])


if __name__=='__main__':
    execute(sys.argv[1],11900,8,2048)
