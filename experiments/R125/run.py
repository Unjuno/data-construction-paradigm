from pathlib import Path
from time import perf_counter
import csv
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R124.run import np,MASKS,choose,evaluate,risk
from R122.run import likelihood
from R117.run import passage,probabilities


def short(L):
    p = .5+np.arange(-4,5)/(8*L)
    probs = np.vstack([likelihood(v).reshape(2,9) for v in p])
    y = np.column_stack([np.repeat(np.arange(-4,5),2),np.tile([0,1],9)])
    return probs,y


def grid(probs,y,budget,counts,partner=95):
    rows = []
    for n in counts:
        u = evaluate(probs@MASKS[237],budget-n,y)[0]
        v = evaluate(probs@MASKS[partner-1],n,y)[0]
        m = (u[:,:,None]*v[:,None,:]).reshape(18,-1)
        np.testing.assert_allclose(m.sum(1),1,atol=1e-12,rtol=0)
        rows.append(risk(m,y))
    return np.array(rows)


def backward(L,p,rho):
    # Condition on the most recent count. The first draw is stationary.
    q = probabilities(p)
    a = (1-rho)*q+rho*np.eye(3)
    result = []
    for up in (True,False):
        v = np.zeros((L*L//2+L//2,3))
        for _ in range(L*L//2):
            g = np.column_stack([v[1:,0],v[:-1,1],np.r_[1.,v[:-2,2]]])
            if up:
                g[0,1] = 1
            v = g@a.T
        result.append(v[L//2-1]@q)
    return result


def labels(L):
    p = .5+np.arange(-4,5)/(8*L)
    rows = []
    for rho in (0,.6):
        f = passage(L,p,rho).T
        np.testing.assert_allclose(f,[backward(L,x,rho) for x in p],atol=1e-10,rtol=0)
        rows.append(f)
    return np.stack(rows,axis=1).reshape(18,2)


def trial():
    probs,y = short(24)
    locked = []
    for n,step in [(64,1),(256,8)]:
        clock = perf_counter()
        counts = np.arange(0,n+1,step)
        values = grid(probs,y,n,counts)/y.var(0)
        j = choose(values.sum(1))
        locked.append((n,counts,values,j,perf_counter()-clock))
    old = np.genfromtxt(root/'R124/frontier.csv',delimiter=',',names=True)
    start = perf_counter()
    hit = labels(24)
    setup = perf_counter()-start
    for n,counts,values,j,elapsed in locked:
        start = perf_counter()
        ref = old[old['budget']==n]
        np.testing.assert_allclose(grid(*short(32),n,counts),np.column_stack([ref['drift'],ref['law']]),atol=1e-11,rtol=0)
        target = grid(probs,hit,n,counts).mean(1)
        single = min(evaluate(probs@m,n,hit)[1].mean() for m in MASKS)
        audit = perf_counter()-start
        for i,k in enumerate(counts):
            yield n,k,int(i==j),int(ref['selected'][i]),*values[i],target[i],single,elapsed,setup,audit


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n partner selected source drift law target single search_s setup_s audit_s'.split())
        out.writerows(trial())
