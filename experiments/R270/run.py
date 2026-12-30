import sys
import csv
from pathlib import Path
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R266.run import dual,DEN,np


def trial():
    bits,m = dual()
    x = bits@np.array([2,1])
    for r in (F(0),F(1,3),F(1,2),F(2,3),F(1)):
        d = (m[1]-m[0]).astype(object).reshape((4,)*6)
        for axis in range(6):
            d = (1-r)*d+(r/4)*d.sum(axis=axis,keepdims=True)
        tv = parity = ends = 0
        for row,raw in zip(x,d.ravel()):
            v = raw/DEN
            clean = endpoint = 1
            factored = F(3,256*4**6)
            for i,j,k in (row[:3],row[3:]):
                u = (4*int(i==j)-1)*(4*int(j==k)-1)
                w = 4*int(i==k)-1
                clean *= u
                endpoint *= w
                factored *= (1-r)**2*((1-r)*u+r*w)
            assert v==factored
            tv += abs(v)/2
            parity += v*(clean>0)
            ends += v*(endpoint>0)
        assert tv==(parity if r<=F(1,2) else ends)
        yield [r,tv,parity,ends]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rate tv parity endpoints'.split())
        out.writerows(trial())
