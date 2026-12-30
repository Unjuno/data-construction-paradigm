import sys
from pathlib import Path
import csv
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R115.run import np,lock,predict,design,distribution,optimal,metrics
from R72.run import forward


def backward(L,p,first):
    # Index zero is the last even site below the odd barrier.
    steps = L*L//2
    start = L//2-1
    size = start+steps+1
    f = np.zeros(size)
    for _ in range(steps):
        g = 2*p*(1-p)*f[:-1]+(1-p)**2*f[1:]
        g[1:] += p*p*f[:-2]
        g[0] += p*p
        if first:
            g[0] += 2*p*(1-p)*(1-f[0])
        f = g
    return f[start]


def law(n,L=32):
    k = np.linspace(-1,1,n)
    k *= np.sqrt((20/3)/np.mean(k*k))
    assert abs(k.mean())<1e-12 and abs(k.var()-20/3)<1e-12
    p = .5+k/(8*L)
    y = []
    for first in (True,False):
        for prob in p:
            v = forward(L,prob,first)
            assert abs(backward(L,prob,first)-v)<1e-10
            y.append(v)
    return p,np.array(y)


def trial():
    start = perf_counter()
    frozen = [r for s in range(11400,11432) for r in lock(s) if r[1]==0 and r[2]!='rematch']
    setup = perf_counter()-start
    old = np.genfromtxt(Path(__file__).parents[1]/'R115/posterior.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    for n in (9,33,129,257):
        clock = perf_counter()
        p,y = law(n)
        x,joint = distribution(p,.5)
        mean,median = optimal(joint,y)
        preds = [(-1,'mean',mean),(-1,'median',median)]
        for seed,_,name,params,model,*_ in frozen:
            preds.append((seed,name,predict(model,design(x,'learn',params))))
        for seed,name,pred in preds:
            values = metrics(joint,y,pred,mean,median)
            if n==9:
                r, = old[(old['q']==.5)&(old['seed']==seed)&(old['arm']==name)]
                np.testing.assert_allclose(values,[r[k] for k in ('mse','mae','distance_mean','distance_median')],atol=1e-10,rtol=0)
            yield [n,seed,name,*values,setup,perf_counter()-clock]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('points seed arm mse mae distance_mean distance_median setup_s grid_s'.split())
        out.writerows(trial())
