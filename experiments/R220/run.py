import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R219.run import np,laws,template,factor
from R205.run import draw

RHOS = (.3,.6,.9)


def tensor(p):
    a,b = np.split(p,2)
    def cube(x):
        return np.einsum('ni,nj,nk->ijk',x,x,x,optimize=True)
    return (cube(a)-cube(b))/54


def trial():
    start = perf_counter()
    codes = draw(np.random.default_rng(22000),512)
    for rho in RHOS:
        p = laws(12,rho)
        T = tensor(p)
        D = template(12)*factor(rho)
        np.testing.assert_allclose(T.sum(2),D,atol=1e-12,rtol=0)
        for i,code in enumerate(codes):
            M = np.eye(4)[code]
            t = tensor(p@M)
            if i<10:
                check = np.einsum('ijk,ia,jb,kc->abc',T,M,M,M,optimize=True)
                np.testing.assert_allclose(t,check,atol=1e-12,rtol=0)
            yield [rho,i,'m'+''.join(map(str,code)),abs(M.T@D@M).sum()/2,
                   abs(t).sum()/2,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho idx code pair triple elapsed_s'.split())
        out.writerows(trial())
