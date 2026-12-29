import sys
import csv
from pathlib import Path
from time import perf_counter
from itertools import product
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R117.run import np,passage,probabilities


def path_laws(p,rho,n):
    seq = np.array(list(product(range(3),repeat=n)))
    a = probabilities(p)
    local = a[seq[:,0]].copy()
    for i in range(1,n):
        local *= rho*(seq[:,i]==seq[:,i-1])+(1-rho)*a[seq[:,i]]
    same = (seq==seq[:,:1]).all(1)
    whole = (1-rho)*a[seq].prod(1)+rho*a[seq[:,0]]*same
    laws = np.stack([local,whole])
    np.testing.assert_allclose(laws.sum(1),1,atol=1e-12,rtol=0)
    return seq,laws,same


def trial():
    old = np.genfromtxt(root/'R117/persistence.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    for L in (4,8,16,32):
        start = perf_counter()
        p = .5+np.arange(-4,5)/(8*L)
        iid = passage(L,p,0.)
        sticky = passage(L,p,1.)
        np.testing.assert_allclose(sticky,np.tile(p**2,(2,1)),atol=1e-12,rtol=0)
        for rho in (.3,.6):
            local = passage(L,p,rho)
            whole = (1-rho)*iid+rho*p**2
            if rho==.6:
                ref = old[(old['L']==L)&(old['model']=='known')]
                np.testing.assert_allclose(local.ravel(),ref['persistent'],atol=1e-12,rtol=0)
            for j,prob in enumerate(p):
                _,u,_ = path_laws(prob,rho,2)
                np.testing.assert_allclose(u[0],u[1],atol=1e-14,rtol=0)
                _,v,same = path_laws(prob,rho,3)
                triple = v[:,same].sum(1)
                tv = abs(v[0]-v[1]).sum()/2
                for i in range(2):
                    d = local[i,j]-whole[i,j]
                    yield [L,rho,j-4,i,local[i,j],whole[i,j],d*d/4,d*d/2,tv,*triple,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L rho k orientation local global_hit ambiguity frozen tv triple_local triple_global cumulative_s'.split())
        out.writerows(trial())
