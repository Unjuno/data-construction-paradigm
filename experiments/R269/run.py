import csv
import sys
from itertools import product
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R266.run import dual,np,DEN


def trial():
    bits,m = dual()
    p = (m/DEN).reshape((2,)+(4,)*6)
    e = np.array([0,1,3,4])
    changes = (bits[:,e]!=bits[:,e+1]).any(2)
    even = changes.sum(1)%2==0
    for r in (0,.125,.25,.5,.75,1):
        hidden = np.zeros_like(p)
        disclosed = 0
        for mask in product(range(2),repeat=6):
            axes = tuple(i+1 for i,v in enumerate(mask) if v)
            q = np.broadcast_to(p.mean(axis=axes,keepdims=True),p.shape)
            weight = r**sum(mask)*(1-r)**(6-sum(mask))
            hidden += weight*q
            disclosed += weight*abs(q[1]-q[0]).sum()/2
        alt = p
        for axis in range(1,7):
            alt = (1-r)*alt+r*alt.mean(axis=axis,keepdims=True)
        np.testing.assert_array_equal(alt,hidden)
        flat = hidden.reshape(2,-1)
        np.testing.assert_array_equal(flat.sum(1),[1,1])
        delta = flat[1]-flat[0]
        tv = abs(delta).sum()/2
        parity = delta[even].sum()
        corr = (flat.mean(0)[~changes[:,0]].sum()-.25)/.75
        assert corr==.5*(1-r)**2 and parity<=tv<=disclosed
        yield [r,tv,parity,disclosed,corr]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rate tv parity disclosed corr'.split())
        out.writerows(trial())
