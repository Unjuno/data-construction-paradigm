import csv
import sys
from itertools import product
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R21.run import np,metrics,channel,quantile_codes,encode

GRID = list(product([1,.75,.5,.375,.25,.125],[0,.05,.1,.2,.4,.8]))


def counter(n,r,a):
    j = np.arange(15)
    step = np.broadcast_to(np.eye(16),(8,16,16)).copy()
    advance = np.arange(1,9)[:,None]/(8*n)*r/(1+a*j)
    step[:,j,j] -= advance
    step[:,j,j+1] = advance
    return np.linalg.matrix_power(step,64*n)[:,0,:].T


def information(mass):
    marginal = mass.mean(1)
    entropy = -marginal@np.log2(marginal)
    return entropy+(mass*np.log2(mass)).sum()/8,entropy


def select():
    scores = [information(counter(16,*pair)) for pair in GRID]
    return dict(mi=max(range(len(GRID)),key=lambda i:scores[i][0]),
                entropy=max(range(len(GRID)),key=lambda i:scores[i][1]),
                constant=max((i for i,p in enumerate(GRID) if p[1]==0),
                             key=lambda i:scores[i][0]),clip=0)


def run(path):
    start = perf_counter()
    choices = select()
    duration = perf_counter()-start
    with open(path,'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n r a role mi entropy mse residual search_s'.split())
        for n in (16,64,256,1024):
            for i,(r,a) in enumerate(GRID):
                mass = counter(n,r,a)
                if a==0:
                    full = channel(n,1,r)
                    ref = encode(full,np.minimum(np.arange(len(full)),15))
                    np.testing.assert_allclose(mass,ref,atol=1e-10,rtol=0)
                roles = ' '.join(k for k,v in choices.items() if v==i)
                mse,_,_,res = metrics(n,mass)
                out.writerow([n,r,a,roles,*information(mass),mse,res,duration])
            full = channel(n,1)
            mass = encode(full,quantile_codes(full))
            mse,_,_,res = metrics(n,mass)
            out.writerow([n,'','','offline',*information(mass),mse,res,duration])


if __name__=='__main__':
    run(sys.argv[1])
