import csv
import sys
from pathlib import Path
from math import comb
from scipy.stats import binom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R52.run import np,world,unresolved,known_risk,first_hit,evaluate
from R51.run import posterior


def variance(h,e):
    a = binom.pmf(np.arange(h+1),h,e)
    b = a[::-1]
    return .5*np.divide(a*b,a+b,out=np.zeros_like(a),where=a+b>0).sum()


def fixed(p,B,r,h):
    base = unresolved(p,B-2*h,r-h)
    return np.pad(base*comb(r,h)*(2*p*(1-p))**h,((h,h),(0,0)))


def components(L,B,r,stop,world_data=None):
    p,t = world(L) if world_data is None else world_data
    mass = np.zeros(len(p))
    result = []
    for j in range(r+1):
        m = first_hit(p,B,j) if stop and j else fixed(p,B,r,j)
        h = int(j>0) if stop else j
        mass += m.sum(0)
        mu = posterior(m,t)
        scale = m.sum(1)@((mu[:,0]-mu[:,1])**2)/len(p)
        result.append((h,known_risk(m,t),scale))
    assert abs(mass-1).max()<1e-9
    return result


def score(parts,e):
    return sum(base+scale*variance(h,e) for h,base,scale in parts)


if __name__=='__main__':
    L,B = 32,8192
    a = components(L,B,8,True)
    f = components(L,B,7,False)
    zero = evaluate(L,B,0)[0]
    with open(sys.argv[1],'x') as out:
        writer = csv.writer(out,lineterminator='\n')
        writer.writerow(['error','adaptive','fixed','zero'])
        for i in range(101):
            e = i/200
            writer.writerow([e,score(a,e),score(f,e),zero])
