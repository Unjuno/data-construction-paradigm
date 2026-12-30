from pathlib import Path
from time import perf_counter
from functools import lru_cache
from scipy.stats import binom
import sys
import csv
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R129.run import np,short,MASKS,posterior,decoder,replay,score

RATES = (0,.15,.27,.3,.45,.6)


@lru_cache(None)
def expanded(L,j,n):
    # Collapse the grid posterior onto endpoint weights after conditioning.
    p = short(L)[0].reshape(9,2,9)
    u = np.linspace(0,1,n)
    weights = np.column_stack((1-u,u))
    obs = weights@p
    def pmf(mask,size):
        prob = obs@MASKS[mask-1]
        return binom.pmf(np.arange(size+1),size,prob[:,:,None])
    x,y = pmf(238,64-j),pmf(95,j)
    m = (x[:,:,:,None]*y[:,:,None,:]).reshape(9,n,-1)
    np.testing.assert_allclose(m.sum(2),1,atol=1e-12,rtol=0)
    result = posterior((weights.T@m).reshape(18,-1))
    if n==2:
        np.testing.assert_allclose(result,decoder(L,j),atol=1e-12,rtol=0)
    return result


def trial():
    clock = perf_counter()
    models = [r for r in replay() if r[3]=='affine']
    training = perf_counter()-clock
    locked = []
    for seed,L,_,_,f,j,*_ in models:
        for n in (2,17,33,0):
            start = perf_counter()
            if n==0:
                midpoint = np.repeat(f.reshape(9,2,2).mean(1),2,axis=0)
                pred = expanded(L,j,2)@((f+midpoint)/2)
            else:
                pred = expanded(L,j,n)@f
            locked.append((seed,L,j,n,pred,perf_counter()-start))
    old = np.genfromtxt(root/'R129/missing.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    baseline = {(r['seed'],r['L'],r['rho']):r['mse'] for r in old if r['arm']=='affine'}
    for seed,L,j,n,pred,cost in locked:
        for rho in RATES:
            start = perf_counter()
            result = score(L,j,pred,rho)
            if n==2 and rho!=.27:
                assert abs(result[0]-baseline[seed,L,rho])<1e-11
            yield [seed,L,j,n,rho,*result,training,cost,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed L partner grid rho mse ideal excess bias training_s predict_s audit_s'.split())
        out.writerows(trial())
