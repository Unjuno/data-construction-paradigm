import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R277.run import path,F,A,B
from R283.run import law,np


def group(s,r):
    def component(q):
        v = path(q*s,r,3)
        return np.outer(v,v)
    out = np.stack([sum(w*component(q) for q,w in mix) for mix in (A,B)])
    assert np.all(out.sum((1,2))==1)
    return out


def summary(p):
    z = np.array([F(3,2),F(1,2),F(-1,2),F(-1,2)])
    ends = np.array([1,0,1,0])
    mean = p.sum(0)/2
    d = p[1]-p[0]
    return (mean@z).sum(),z@mean@z,(mean@ends).sum(),abs(d).sum()/2


def trial():
    for s in (F(1),F(3,4),F(1,2),F(1,4)):
        x = group(s,F(0))
        y = group(F(1),1-s)
        np.testing.assert_array_equal(y,law(1-s))
        if s==1:
            np.testing.assert_array_equal(x,y)
        a,b = summary(x),summary(y)
        dx,dy = x[1]-x[0],y[1]-y[0]
        yield [s,*a,*b,int((dx*dy<0).sum()),dx[dy>0].sum(),dy[dx>0].sum()]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('scale x1 x2 xe xtv y1 y2 ye ytv conflicts x_cross y_cross'.split())
        out.writerows(trial())
