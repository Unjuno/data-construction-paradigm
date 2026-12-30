import csv
import sys
import numpy as np
from scipy.stats import binom
from scipy.special import softmax


def risk(n,b):
    p = np.arange(1,9)/(8*n)
    target = (1-(1-2*p)**n)/2
    q = (1-(1-2*p)**b)/2
    m = 64*n//b
    ll = binom.logpmf(np.arange(m+1)[:,None],m,q)
    mass = np.exp(ll)
    residual = abs(mass.sum(0)-1).max()
    estimate = softmax(ll,axis=1)@target
    mse = (mass*(estimate[:,None]-target)**2).sum()/8
    return mse,residual,estimate,target


def run(path):
    with open(path,'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n block seed mse residual'.split())
        for n in (16,64,256,1024):
            tables = {}
            for b in (1,n//4,n//2):
                mse,residual,tables[b],target = risk(n,b)
                out.writerow([n,b,0,mse,residual])
        for seed in range(2000,2032):
            rng = np.random.default_rng(seed)
            k = rng.integers(1,9,size=256)
            counts = rng.binomial(n//4,k[:,None]/(8*n),size=(256,256))
            for b,table in tables.items():
                if b==1:
                    idx = counts.sum(1)
                else:
                    idx = (counts.reshape(256,-1,b//(n//4)).sum(2)%2).sum(1)
                out.writerow([n,b,seed,np.mean((table[idx]-target[k-1])**2),''])


if __name__=='__main__':
    run(sys.argv[1])
