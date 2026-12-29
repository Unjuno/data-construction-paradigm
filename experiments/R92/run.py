import sys
import csv
from time import perf_counter
from pathlib import Path
from itertools import combinations_with_replacement
from math import factorial
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R90.run import np,law


def mechanisms(b,length=None):
    dist = law(b,32//b if length is None else length)
    independent,common = [],[]
    for h in range(b+1):
        mass = sum(dist[h,u] for u in range(h+1))
        np.testing.assert_allclose(mass[0],mass[1],atol=1e-14,rtol=0)
        for u in range(h//2+1):
            independent.append(dist[h,u]*(1 if 2*u==h else 2))
            common.append(np.repeat(mass.mean() if u==0 else 0.,2))
    return np.array(independent),np.array(common)


def histories(k,n):
    ids = np.array(list(combinations_with_replacement(range(k),n)))
    counts = np.zeros((len(ids),k),dtype=np.int16)
    np.add.at(counts,(np.arange(len(ids))[:,None],ids),1)
    fac = np.array([factorial(i) for i in range(n+1)])
    return ids,fac[n]/fac[counts].prod(1)


def evaluate(ind,common,ids,mult,rho):
    truth = (1-rho)*ind+rho*common
    joint = .5*mult[:,None]*truth[ids].prod(1)
    np.testing.assert_allclose(joint.sum(0),.5,atol=1e-10,rtol=0)
    obs = joint.sum(1)
    low = np.divide(joint[:,0],obs,out=np.zeros_like(obs),where=obs>0)
    frozen = expit(np.log(ind[:,0]/ind[:,1])[ids].sum(1))
    def mse(prob):
        return .45**2*np.sum(joint[:,0]*(1-prob)**2+joint[:,1]*prob**2)
    return mse(frozen),mse(low),.45**2*joint[:,1]@(frozen**2)


def source():
    bank = np.genfromtxt(Path(__file__).parents[1]/'R91/search.csv',delimiter=',',names=True)
    row, = bank[bank['selected']==1]
    assert (row['blocks'],row['episodes'])==(8,5)
    return row


if __name__=='__main__':
    start = perf_counter()
    row = source()
    weight = row['target']/row['variance']
    ind,common = mechanisms(8)
    ids,mult = histories(len(ind),5)
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho frozen supplied high_contribution uncalibrated histories cumulative_s'.split())
        for rho in (0,.1,.25,.5,1):
            frozen,best,high = evaluate(ind,common,ids,mult,rho)
            if rho==0:
                assert abs(np.log(frozen/row['variance']))<=np.log(row['factor'])
                assert abs(frozen-best)<1e-12
            if rho==1:
                assert abs(best-.45**2/4)<1e-12
            out.writerow([rho,weight*frozen,weight*best,weight*high,weight*.45**2/4,
                          len(ids),perf_counter()-start])
