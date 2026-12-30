import csv
import sys
from pathlib import Path
from time import perf_counter
from scipy.special import gammaln
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R220.run import np,laws,tensor

SIZES = (3,8,16,32,64)


def counts(n):
    c = np.array([(i,j,k,n-i-j-k) for i in range(n+1)
                  for j in range(n-i+1) for k in range(n-i-j+1)])
    return c,gammaln(n+1)-gammaln(c+1).sum(1)


def score(p,c,m):
    prob = np.exp(c@np.log(p).T+m[:,None])
    np.testing.assert_allclose(prob.sum(0),1,atol=1e-10,rtol=0)
    a,b = np.split(prob,2,axis=1)
    return abs(a.mean(1)-b.mean(1)).sum()/2


def trial():
    start = perf_counter()
    old = np.genfromtxt(Path(__file__).resolve().parents[1]/'R220/ranks.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    for n in SIZES:
        c,m = counts(n)
        for rho in (.35,.85):
            for j in (489,172):
                assert old['idx'][j]==j
                M = np.eye(4)[list(map(int,old['code'][j][1:]))]
                p = laws(32,rho)@M
                tv = score(p,c,m)
                if n==3:
                    np.testing.assert_allclose(tv,abs(tensor(p)).sum()/2,atol=1e-12)
                yield [n,rho,j,len(c),tv,(1+tv)/2,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('views rho idx states tv accuracy elapsed_s'.split())
        out.writerows(trial())
