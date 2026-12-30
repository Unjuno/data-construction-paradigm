import csv
import sys
from pathlib import Path
from itertools import product
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R258.run import setup,np,graph,design


def sign(a,b):
    # sign of a + b sqrt(3) for integer coefficients
    return np.where(a*b>=0,np.sign(a+b),np.sign(a)*np.sign(a*a-3*b*b))


def trial():
    x,p,graphs = setup()
    edges,(i,j),_ = design(graphs)
    true = graphs.index(graph(range(6)))
    w = p.mean(0)
    moments = np.where(i//3!=j//3,0,np.where(j-i==1,8,5))
    for row in product(range(3),repeat=6):
        s = np.array(row)
        y = (x==s).astype(int)
        q = w@y
        cov = w@(y[:,i]*y[:,j])-q[i]*q[j]
        same = s[i]==s[j]
        expected = (same*q[i]-q[i]*q[j])*moments/16
        np.testing.assert_allclose(cov,expected,atol=1e-13,rtol=0)
        var = q*(1-q)
        corr = abs(cov)/np.sqrt(var[i]*var[j])
        raw = w@(y[:,i]==y[:,j])
        scores = np.stack([corr,raw,np.maximum(raw,1-raw)])[:,edges].sum(2)
        diff = scores-scores[:,true,None]
        mixed = (s[i]==1)^(s[j]==1)
        a = (moments*np.where(same,3,np.where(mixed,0,1)))[edges].sum(1)
        b = (moments*mixed)[edges].sum(1)
        exact = sign(a-a[true],b-b[true])
        numeric = np.where(abs(diff)<1e-12,0,np.sign(diff))
        np.testing.assert_array_equal(exact,numeric[0])
        status = np.where((numeric>0).any(1),-1,np.where((numeric==0).sum(1)>1,0,1))
        mass = np.bincount(y@(2**np.arange(6)),weights=p[1]-p[0])
        tv = np.abs(mass).sum()/2
        assert tv<=507/32768
        yield ['s'+''.join(map(str,row)),*status,tv]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('sensor corr raw assignment tv'.split())
        out.writerows(trial())
