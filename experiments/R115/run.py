from pathlib import Path
from time import perf_counter
import sys
import csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R114.run import np,lock,reference,design,predict


def counts(p,q,n):
    a = np.array([(1-p)**2,2*p*(1-p),p*p])
    def polynomial(x):
        one = (1-q)*np.convolve(x,x)
        one[::2] += q*x
        total = np.ones(1)
        for _ in range(n):
            total = np.convolve(total,one)
        return total
    all_paths = polynomial(a)
    a[1] = 0
    absent = polynomial(a)
    assert abs(all_paths.sum()-1)<1e-12 and np.min(all_paths-absent)>-1e-15
    return np.maximum(0,all_paths-absent),absent


def distribution(p,q,L=32,n=64):
    present,missing = np.stack([counts(v,q,n) for v in p],axis=2)
    zeros = np.zeros_like(present)
    joint = np.block([[present,zeros],[zeros,present],[missing,missing]])/(2*len(p))
    np.testing.assert_allclose(joint.sum(0),1/(2*len(p)),atol=1e-12,rtol=0)
    x = np.column_stack([np.tile(np.arange(4*n+1)/(2*n)-1,3),
                         np.repeat([1,-1,0],4*n+1),np.full(len(joint),1/L)])
    keep = joint.sum(1)>0
    return x[keep],joint[keep]


def optimal(joint,y):
    mass = joint.sum(1)
    order = np.argsort(y)
    weights = joint[:,order]/mass[:,None]
    median = y[order[(weights.cumsum(1)>=.5).argmax(1)]]
    mean = joint@y/mass
    return mean,median


def metrics(joint,y,pred,mean,median):
    err = pred[:,None]-y
    mass = joint.sum(1)
    return [(joint*err**2).sum(),(joint*abs(err)).sum(),mass@abs(pred-mean),mass@abs(pred-median)]


def trial():
    clock = perf_counter()
    frozen = [r for s in range(11400,11432) for r in lock(s) if r[1]==0 and r[2]!='rematch']
    setup = perf_counter()-clock
    clock = perf_counter()
    p,t = reference(32)
    y = t.ravel()
    for q in (0,.5,1):
        x,joint = distribution(p,q)
        mean,median = optimal(joint,y)
        for name,pred in [('mean',mean),('median',median),('prior',np.full(len(x),y.mean()) )]:
            yield [q,-1,name,*metrics(joint,y,pred,mean,median),setup,perf_counter()-clock]
        if q==.5:
            for seed,_,name,params,model,*_ in frozen:
                pred = predict(model,design(x,'learn',params))
                yield [q,seed,name,*metrics(joint,y,pred,mean,median),setup,perf_counter()-clock]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('q seed arm mse mae distance_mean distance_median setup_s cumulative_s'.split())
        out.writerows(trial())
