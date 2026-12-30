import sys
import csv
from pathlib import Path
from fractions import Fraction as F
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R277.run import tables
from R282.run import AGREE


def law(r):
    return np.array(tables(r)[3,3],object).transpose(2,0,1)


def evidence(p):
    short = p@np.array([[1,0],[0,1],[1,0],[0,1]],object)
    result = []
    for a,b in ((short,p),(p,short)):
        v = a.reshape(2,4,-1,1)*b.reshape(2,1,1,-1)
        result.append((v[1]-v[0]).reshape(4,-1))
    return np.stack(result,axis=1)


def trial():
    clean,noise = law(F(0)),law(F(1))
    source = evidence(law(F(1,4)))
    route = np.maximum(source,0).sum(2).argmax(1)
    idx = np.arange(4),route
    for r in (F(7,20),F(11,20),F(3,4)):
        ind = law(r)
        shared = (1-r)*clean+r*noise
        for axis in (1,2):
            assert np.array_equal(shared.sum(axis),ind.sum(axis))
        assert np.all(shared.sum((1,2))==1) and np.any(shared!=ind)
        for flag,p in enumerate((ind,shared)):
            q = p.sum(0)/2
            cov = AGREE@q@AGREE-(AGREE@q.sum(1))**2
            d = evidence(p)
            scores = [d[idx][rule[idx]>0].sum() for rule in (source,evidence(ind),d)]
            yield [r,flag,cov,*scores,np.maximum(d,0).sum(2).max(1).sum()]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rate shared covariance frozen independent correct optimum'.split())
        out.writerows(trial())
