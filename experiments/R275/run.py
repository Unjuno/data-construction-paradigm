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
    for key,ids in bins.items():
        assert (table[:,:,ids]==table[:,:,ids[:1]]).all()
        yield (bool(key[1]),bool(key[4])),table[:,:,ids].sum(2).astype(object).tolist()


from R274.run import tv


def trial():
    blocks = list(coefficients())
    with open(Path(__file__).resolve().parents[1]/'R273/repeated.csv') as f:
        ref = F(next(csv.DictReader(f))['ends3'])
    for r in (F(1,4),F(1,2),F(13,25),F(3,4),F(1)):
        groups = defaultdict(list)
        w = ((1-r)**2,r*(1-r)/4,r*(1-r)/4,r*r/16)
        for key,block in blocks:
            groups[key].append(tuple(sum(i*j for i,j in zip(w,col))/DEN for col in zip(*block)))
        ends = {k:tuple(map(sum,zip(*v))) for k,v in groups.items()}
        assert len(ends)==4
        rows = []
        for u,first in groups.items():
            for v,second in groups.items():
                a,b = (x*y for x,y in zip(ends[u],ends[v]))
                mass = (a+b)/2
                middle = sum(abs(x*z-y*t) for x,y in first for z,t in second)/2
                extra = sum(abs(a*x-b*y) for x,y in ends.values())/2
                pattern = ''.join(str(int(i)) for i in u+v)
                rows.append([r,pattern,mass,middle,extra,int(extra>middle)])
        assert sum(row[2] for row in rows)==1
        assert sum(row[3] for row in rows)==tv(r,[b for _,b in blocks])
        assert sum(row[4] for row in rows)==ref
        yield from rows


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rate pattern mass middle extra new_group'.split())
        out.writerows(trial())
