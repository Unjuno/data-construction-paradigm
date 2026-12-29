import sys
import csv
from pathlib import Path
from scipy.stats import binom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R30.run import np,world,joint,small,risk
from R37.run import targets


def channels():
    p,_ = world(1024)
    q = 2*p*(1-p)
    x = np.r_[q,.1*q,q,q]
    y = np.r_[q,q,q,.1*q]
    first = binom.pmf(np.arange(257)[:,None],256,x)
    second = binom.pmf(np.arange(171)[:,None],170,y)
    raw = joint(first,second)
    yield 'raw',raw
    a,b = np.indices((257,171)).reshape(2,-1)
    clipped = np.zeros((16,32))
    np.add.at(clipped,4*np.minimum(a,3)+np.minimum(b,3),raw)
    for r in (.125,.25,.5,.75,1):
        mass = joint(small(x,256,r),small(y,170,r))
        if r==1:
            np.testing.assert_allclose(mass,clipped,atol=1e-12,rtol=0)
        yield r,mass


if __name__=='__main__':
    t = targets()['terminal']
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('retention risk entropy zero residual'.split())
        for name,mass in channels():
            p = mass.mean(1)
            h = -p[p>0]@np.log2(p[p>0])
            out.writerow([name,risk(mass,t)/t.var(),h,p[0],abs(mass.sum(0)-1).max()])
