import sys
import csv
from math import comb
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R68.run import GRIDS,binom,np,components,likelihood


def split(d,h,u,early):
    # Conditional on counts of positive, negative and absent reports.
    w = np.zeros((early+1,early+1))
    for i in range(min(u,early)+1):
        for j in range(min(h-u,early-i)+1):
            w[i+j,abs(i-j)] += (comb(u,i)*comb(h-u,j)*comb(d-h,early-i-j)
                                /comb(d,early))
    assert abs(w.sum()-1)<1e-12
    return w


def contributions(L,B,d,early,world_data=None):
    mass = np.zeros((early+1,early+1))
    cost = np.zeros_like(mass)
    grid = GRIDS[2]
    p = .5+np.arange(-4,5)/(8*L)
    for h,base,scale in components(L,B,d,False,world_data):
        prob_h = binom.pmf(h,d,2*p*(1-p)).mean()
        a = binom.pmf(np.arange(h+1)[:,None],h,grid).mean(1)
        for u,(x,y) in enumerate(zip(a,a[::-1])):
            weight = (x+y)/2*split(d,h,u,early)
            mass += weight*prob_h
            cost += weight*(base+scale*x*y/(x+y)**2)
    return mass,cost


def gates(L,B,early,late,world_data=None):
    mass,stop = contributions(L,B,early,early,world_data)
    other,more = contributions(L,B,late,early,world_data)
    np.testing.assert_allclose(mass,other,atol=1e-12,rtol=0)
    assert abs(mass.sum()-1)<1e-12
    return mass,stop,more


if __name__=='__main__':
    mass,stop,more = gates(32,8192,8,32)
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('threshold risk stopped probes transitions'.split())
        for q in range(10):
            prob = mass[:,q:].sum()/mass.sum()
            probes = 32-24*prob
            out.writerow([q,stop[:,q:].sum()+more[:,:q].sum(),prob,probes,2*(8192-probes)])
