import csv
import sys
from pathlib import Path
from time import perf_counter
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R126.run import np,short,grid,choose,labels,SIZES
from R125.run import MASKS,evaluate


def fit(sizes):
    tables = np.stack([labels(L) for L in sizes])
    coef = np.polyfit(1/np.array(sizes),tables.reshape(len(sizes),-1),1).reshape(2,18,2)
    return tables[-1],coef


def likelihood(p,n,k):
    a = evaluate(p@MASKS[237],n-k,np.ones((18,1)))[0]
    b = evaluate(p@MASKS[94],k,np.ones((18,1)))[0]
    return (a[:,:,None]*b[:,None,:]).reshape(18,-1)


def audit(m,y,f):
    mass = m.sum(0)
    post = np.divide(m,mass,out=np.zeros_like(m),where=mass>0)
    err = (post.T@(f-y))**2
    bias = (mass@err).mean()/18
    pred = post.T@f
    direct = sum((m*(pred[:,i]-y[:,i,None])**2).sum() for i in (0,1))/36
    return bias,direct


def lock():
    clock = perf_counter()
    frozen,coef = fit([4,6,8])
    setup = perf_counter()-clock
    for L in SIZES:
        p = short(L)[0]
        for n,step in [(64,1),(256,8)]:
            counts = np.arange(0,n+1,step)
            for name,f in [('frozen',frozen),('affine',np.clip(coef[0]/L+coef[1],0,1))]:
                start = perf_counter()
                values = grid(p,f,n,counts).mean(1)
                k = counts[choose(values)]
                yield L,n,name,k,f,setup,perf_counter()-start


def trial():
    locked = list(lock())
    old = np.genfromtxt(root/'R126/scales.csv',delimiter=',',names=True)
    for L,n,name,k,f,setup,search in locked:
        clock = perf_counter()
        if name=='frozen':
            if n==64:
                y = labels(L)
            p = short(L)[0]
            counts = np.arange(0,n+1,1 if n==64 else 8)
            values = grid(p,y,n,counts).mean(1)
            r, = old[(old['L']==L)&(old['n']==n)]
            assert k==r['proxy_k']
        optimal = values.min()
        base = values[counts==k].item()
        if name=='frozen':
            assert abs(base-r['proxy'])<1e-11
        bias,total = audit(likelihood(p,n,k),y,f)
        assert abs(base+bias-total)<1e-11
        yield L,n,name,k,np.mean((f-y)**2),optimal,base-optimal,bias,total,setup,search,perf_counter()-clock


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L n name partner table optimum regret bias total setup_s search_s audit_s'.split())
        out.writerows(trial())
