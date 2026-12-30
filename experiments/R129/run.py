import sys
import csv
from pathlib import Path
from time import perf_counter
from functools import lru_cache
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R128.run import np,forms,lock,TEST,likelihood,short
from R125.run import MASKS,evaluate,passage,backward

RATES = (0,.15,.3,.45,.6)


def posterior(m):
    mass = m.sum(0)
    return np.divide(m,mass,out=np.zeros_like(m),where=mass>0).T


@lru_cache(None)
def decoder(L,j):
    return posterior(likelihood(short(L)[0],64,j))


@lru_cache(None)
def truth(L,rho):
    p = .5+np.arange(-4,5)/(8*L)
    y = passage(L,p,rho).T
    if rho==.3:
        np.testing.assert_allclose(y,[backward(L,x,rho) for x in p],atol=1e-10,rtol=0)
    return y


@lru_cache(None)
def deployment(L,j,rho):
    v = short(L)[0].reshape(9,2,9)
    p = v[:,0]+rho/.6*(v[:,1]-v[:,0])
    y = truth(L,rho)
    a = evaluate(p@MASKS[237],64-j,y)[0]
    b = evaluate(p@MASKS[94],j,y)[0]
    m = (a[:,:,None]*b[:,None,:]).reshape(9,-1)
    np.testing.assert_allclose(m.sum(1),1,rtol=0,atol=1e-12)
    ideal = posterior(m)@y
    base = ((y*y).sum()-m.sum(0)@(ideal**2).sum(1))/18
    return m.sum(0)/9,ideal,base


def score(L,j,pred,rho):
    mass,ideal,base = deployment(L,j,rho)
    err = pred-ideal
    bias = mass@(err**2).mean(1)
    return base+bias,base,bias,mass@err.mean(1)


def replay():
    mat = {L:forms(L) for L in TEST}
    return [r for s in range(12800,12832) for r in lock(s,mat) if r[2]==2048]


def trial():
    start = perf_counter()
    rows = replay()
    train = perf_counter()-start
    old = np.genfromtxt(root/'R128/empirical.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    for seed,L,n,name,f,j,*_ in rows:
        clock = perf_counter()
        pred = decoder(L,j)@f
        scores = [score(L,j,pred,r) for r in RATES]
        row, = old[(old['seed']==seed)&(old['L']==L)&(old['paths']==n)&(old['arm']==name)]
        assert j==row['partner'] and abs((scores[0][0]+scores[-1][0])/2-row['total'])<1e-10
        elapsed = perf_counter()-clock
        for rho,result in zip(RATES,scores):
            yield seed,L,name,j,rho,*result,train,elapsed


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed L arm partner rho mse ideal excess bias train_s audit_s'.split())
        out.writerows(trial())
