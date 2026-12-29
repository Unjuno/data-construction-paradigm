from pathlib import Path
from time import perf_counter
from math import comb
import sys
import csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R117.run import np,probabilities


def likelihood(p):
    a = probabilities(p)
    v = np.outer(a,a)
    return np.array([v,.4*v+.6*np.diag(a)])


def classes(p):
    v = likelihood(p)
    same = np.diagonal(v,axis1=1,axis2=2)
    other = 1-same.sum(1)
    return np.column_stack((other,same)),np.column_stack((other,1-other))


def multisets(n,k):
    if k==1:
        yield (n,),1
    else:
        for j in range(n+1):
            for rest,w in multisets(n-j,k-1):
                yield (j,*rest),comb(n,j)*w


def histogram(n,k):
    rows,m = zip(*multisets(n,k))
    return np.array(rows),np.array(m,dtype=float)


def residual(hist,law):
    counts,m = hist
    x,y = np.exp(counts@np.log(law.T)).T*m
    np.testing.assert_allclose([x.sum(),y.sum()],1,atol=1e-11,rtol=0)
    return 2*((x*y)/(x+y)).sum()


def weights():
    data = np.genfromtxt(Path(__file__).parents[1]/'R117/persistence.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    known = data[(data['model']=='known')&(data['L']==32)]
    assert len(known)==18
    return np.array([known['ambiguity'][known['k']==k].mean() for k in range(-4,5)])


def trial():
    w = weights()
    for n in (1,2,4,8,16,32,64):
        start = perf_counter()
        full = histogram(n,4)
        bit = histogram(n,2)
        for k in range(-4,5):
            a,b = classes(.5+k/256)
            u,v = residual(full,a),residual(bit,b)
            assert u<=v+1e-12 and v<=1+1e-12
            yield [n,k,4*n,w[k+4],u*w[k+4],v*w[k+4],perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n k steps isolated full bit cumulative_s'.split())
        out.writerows(trial())
