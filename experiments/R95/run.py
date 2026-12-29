import numpy as np
from scipy.special import beta
from pathlib import Path
from time import perf_counter
import sys
import csv


def table(b,law):
    out = np.zeros((b+1,b+1,2))
    e = np.array([.05,.5])
    for h in range(b+1):
        for u in range(h+1):
            for k in (u,h-u):
                if law=='beta':
                    a,c = 3*e,3*(1-e)
                    likelihood = beta(a+k,c+h-k)/beta(a,c)
                else:
                    common = (k==0)*(1-e)+(k==h)*e
                    likelihood = .75*e**k*(1-e)**(h-k)+.25*common
                out[h,u] += .5*likelihood
    return out


def simulate(rng,b,law,tab):
    worlds = 40//b
    rate = np.repeat([.05,.5],2048)
    shape = len(rate),worlds
    p = .5+rng.integers(-4,5,shape)/64
    orientation = rng.integers(2,size=shape)
    pairs = rng.binomial(2,p[:,:,None,None],size=(*shape,b,4))
    present = (pairs==1).any(3)
    if law=='beta':
        prob = rng.beta(3*rate[:,None],3*(1-rate[:,None]),size=shape)
        flip = rng.random(present.shape)<prob[:,:,None]
    else:
        shared = rng.random(shape)<.25
        flip = rng.random(present.shape)<rate[:,None,None]
        flip = np.where(shared[:,:,None],flip[:,:,:1],flip)
    positive = present & (orientation[:,:,None]^flip).astype(bool)
    likelihood = tab[present.sum(2),positive.sum(2)].prod(1)
    estimate = likelihood@np.array([.05,.5])/likelihood.sum(1)
    squared = (rate-estimate)**2
    return squared[:2048].mean(),squared[2048:].mean()


if __name__=='__main__':
    data = np.genfromtxt(Path(__file__).parents[1]/'R91/search.csv',delimiter=',',names=True)
    row, = data[data['selected']==1]
    weight = row['target']/row['variance']
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed law blocks low high gap seconds'.split())
        for law in ('mixture','beta'):
            for b in (4,8):
                tab = table(b,law)
                for seed in range(9500,9532):
                    start = perf_counter()
                    rng = np.random.default_rng([seed,b,int(law=='beta')])
                    lo,hi = simulate(rng,b,law,tab)
                    out.writerow([seed,law,b,lo,hi,weight*(lo+hi)/2,perf_counter()-start])
