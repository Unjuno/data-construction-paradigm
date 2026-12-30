import csv
import sys
from pathlib import Path
from scipy.stats import binom, poisson
from scipy.linalg import expm
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R26.run import np,channel,risk,world,probs


def event_chain():
    j = np.arange(15)
    step = np.eye(16)
    step[j,j+1] = .5/(1+.05*j)
    step[j,j] -= step[j,j+1]
    return step


def evaluate(kind,n,b,m,q,t):
    # q is either event probability per block or limiting Poisson intensity.
    step = event_chain()
    counts = np.arange(257)[:,None]
    if m is None:
        weights = poisson.pmf(counts,q)
        mass = np.stack([expm(rate*(step-np.eye(16)))[0] for rate in q],axis=1)
    else:
        weights = binom.pmf(counts,m,q)
        mass = channel(q,m,'four')
    state = np.eye(16)[0]
    check = np.zeros_like(mass)
    for w in weights:
        check += np.outer(state,w)
        state = state@step
    residual = max(abs(mass.sum(0)-1).max(),abs(check.sum(0)-1).max())
    return kind,n,b,risk(mass,t),residual,abs(mass-check).max()


def trial():
    for j in range(3,11):
        n = 4**j
        p,t = world(n)
        for kind,b in [('fixed',8),('root',2**j),('prop',n//8)]:
            q,z = probs(p,b)
            yield evaluate(kind,n,b,64*n//b,np.r_[q,z],np.tile(t,2))
    k = np.arange(1,9)
    zero = np.zeros(8)
    target = np.tile(np.r_[-np.expm1(-k/4)/2,zero],2)
    for kind,offset in [('fixed',2*k),('root',zero)]:
        yield evaluate(kind,'limit','',None,np.r_[8*k,zero,8*k,offset],target)
    prob = -np.expm1(-k/32)/2
    yield evaluate('prop','limit','',512,np.r_[prob,zero,prob,zero],target)


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('kind n b mse residual difference'.split())
        out.writerows(trial())
