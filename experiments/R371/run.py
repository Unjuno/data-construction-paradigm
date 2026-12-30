import csv
import sys
from fractions import Fraction as F
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R368.run import GAPS,N,support,comb,combinations


def boundary(a,b,values):
    lo,hi = F(0),F(1)
    for c,d in values:
        slope = (a-c)-(b-d)
        if slope>0:
            lo = max(lo,F(d-b,slope))
        elif slope<0:
            hi = min(hi,F(d-b,slope))
        else:
            assert b>=d
    assert lo<=hi
    return lo,hi


def trial():
    layouts = list(combinations(range(N),4))
    for t in range(1,5):
        tail = [sum(comb(n,j)*15**j*16**(4-n) for j in range(t,n+1)) for n in range(5)]
        values = [tuple(sum(tail[len(support(g,s).intersection(z))] for s in range(N))
                        for g in GAPS) for z in layouts]
        for i,g in enumerate(GAPS):
            best = max(v[i] for v in values)
            for z,v in zip(layouts,values):
                if v[i]==best:
                    lo,hi = boundary(*v,set(values))
                    assert (hi==1 if g==4 else lo==0)
                    yield [t,g,*z,*v,lo,hi]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('threshold merge a b c d value4 value8 lo hi'.split())
        out.writerows(trial())
