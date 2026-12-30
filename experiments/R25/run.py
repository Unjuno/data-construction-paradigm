import csv
import sys
import numpy as np
from scipy.stats import binom


def channel(q,m,mode):
    if mode=='raw':
        return binom.pmf(np.arange(m+1)[:,None],m,q)
    assert mode=='four'
    j = np.arange(15)
    a = np.broadcast_to(np.eye(16),(len(q),16,16)).copy()
    move = q[:,None]*.5/(1+.05*j)
    a[:,j,j] -= move
    a[:,j,j+1] = move
    return np.linalg.matrix_power(a,m)[:,0,:].T


def risk(mass,t):
    a = mass[mass.sum(1)>0]
    pred = (a/a.sum(1)[:,None])@t
    return np.sum(a*(pred[:,None]-t)**2)/len(t)


def world(n):
    p = np.arange(1,9)/(8*n)
    t = (1-(1-2*p)**n)/2
    return p,np.r_[t,np.zeros(8)]


def evaluate(mass,t):
    known = (risk(mass[:,:8],t[:8])+risk(mass[:,8:],t[8:]))/2
    return [risk(mass,t),known,np.mean(t[:8]**2)/4,abs(mass.sum(0)-1).max()]


def trial(n):
    p,t = world(n)
    for b,q in [(1,np.tile(p,2)),(2,np.r_[2*p*(1-p),np.zeros(8)])]:
        for mode in ('raw','four'):
            mass = channel(q,64*n//b,mode)
            yield [n,b,mode,*evaluate(mass,t)]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n block mode mse known_law reset_floor residual'.split())
        for n in (16,64,256,1024):
            out.writerows(trial(n))
