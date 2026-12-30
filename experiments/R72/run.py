from pathlib import Path
import sys
import csv
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R69.run import gates,np
from R50.run import numerator
from R49.run import oracle


def forward(L,p,first):
    # Direct probability flow over positions below the odd barrier.
    a = np.zeros(L*L+L-1)
    a[L*L] = 1
    for _ in range(L*L//2):
        b = np.zeros_like(a)
        b[:-2] += (1-p)**2*a[2:]
        b[2:] += p*p*a[:-2]
        b += 2*p*(1-p)*a
        if first:
            b[-1] -= 2*p*(1-p)*a[-1]
        a = b
    return 1-a.sum()


def reference(L):
    p = .5+np.arange(-4,5)/(8*L)
    t = np.empty((2,9))
    for i,k in enumerate(range(-4,5)):
        even,den = oracle(L,k)
        assert numerator(L,k,L,True)==even==numerator(L,k,L,False)
        for j,first in enumerate((True,False)):
            t[j,i] = numerator(L,k,L-1,first)/den
            assert abs(forward(L,p[i],first)-t[j,i])<1e-9
    return p,t


def trial(L):
    start = perf_counter()
    data = reference(L)
    ref = perf_counter()-start
    for B in (32*L,8*L**2):
        start = perf_counter()
        mass,stop,more = gates(L,B,8,32,data)
        elapsed = perf_counter()-start
        for q in range(10):
            frac = mass[:,q:].sum()/mass.sum()
            yield L,B,q,stop[:,q:].sum()+more[:,:q].sum(),2*(B-32+24*frac),ref,elapsed


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L reads threshold risk transitions reference_s evaluation_s'.split())
        out.writerows(trial(24))
