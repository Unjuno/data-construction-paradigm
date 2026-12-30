import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R214.run import np,laws
from R131.run import probabilities


def factor(r):
    return r**4*(1-r)**3*(1+r)


def template(L):
    out = np.zeros((27,27))
    for k in range(-4,5):
        a = probabilities(.5+k/(8*L))
        P = np.tile(a,(3,1))
        D = np.eye(3)-P
        def vec(F,G):
            return (a[:,None,None]*F[:,:,None]*G[None,:,:]).ravel()
        u = vec(D,P)-vec(P,D)
        v = vec(D,D)
        out += np.outer(u,v)+np.outer(v,u)
    return out/(9*2*3)


def trial():
    start = perf_counter()
    for L in (12,32):
        K = template(L)
        for r in np.linspace(0,1,101):
            a,b = np.split(laws(L,r),2)
            observed = (a.T@a-b.T@b)/54
            expected = K*factor(r)
            yield [L,r,abs(observed).sum()/2,abs(expected).sum()/2,
                   abs(observed-expected).max(),perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('scale rho tv predicted residual elapsed_s'.split())
        out.writerows(trial())
