import sys
import csv
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R266.run import dual,DEN,np


def coefficients():
    bits,mass = dual()
    x = bits@np.array([2,1])
    m = mass.reshape((2,)+(4,)*6)
    terms = [m,m.sum(2,keepdims=True),m.sum(5,keepdims=True),m.sum((2,5),keepdims=True)]
    table = np.stack([np.broadcast_to(z,m.shape).reshape(2,-1) for z in terms])
    bins = defaultdict(list)
    for k,row in enumerate(x):
        key = tuple(row[i]==row[j] for a in (0,3) for i,j in ((a,a+1),(a,a+2),(a+1,a+2)))
        bins[key].append(k)
    for ids in bins.values():
        assert (table[:,:,ids]==table[:,:,ids[:1]]).all()
        yield table[:,:,ids].sum(2).astype(object).tolist()


def tv(r,coeff):
    a,b = r.numerator,r.denominator
    u = 4*(b-a)
    w = (u*u,u*a,u*a,a*a)
    masses = [tuple(sum(i*j for i,j in zip(w,col)) for col in zip(*block)) for block in coeff]
    den = DEN*(4*b)**2
    assert list(map(sum,zip(*masses)))==[den,den]
    return F(sum(abs(x*z-y*t) for x,y in masses for z,t in masses),2*den**2)


def trial():
    coeff = list(coefficients())
    with open(Path(__file__).resolve().parents[1]/'R273/repeated.csv') as f:
        old = list(csv.DictReader(f))
    ref = F(old[0]['ends3'])
    for row in old:
        assert tv(F(row['rate']),coeff)==F(row['full2'])
        assert ref==F(row['ends3'])
    lo,hi = F(1,2),F(3,4)
    for step in range(24):
        mid = (lo+hi)/2
        gap = tv(mid,coeff)-ref
        if gap>0:
            lo = mid
        else:
            hi = mid
        yield [step,mid,gap,lo,hi]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('step mid gap lo hi'.split())
        out.writerows(trial())
