import csv
import sys
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R442.run import choose,np,estimate,ratio,matrix,evolve


def factors(f,order):
    _,groups,joint,_ = estimate(f,order)
    k = choose(1-f[:,:,0],order)
    return 1-groups[np.arange(len(f)),k,:,0],ratio(joint)


def combine(r,p):
    return np.stack([1-r,r*(1-p),r*p],axis=-1)


def worlds(prefix,b,amps):
    rates,jumps,change,jump,tie,dr,dp = [np.random.default_rng([prefix,b,i]) for i in range(7)]
    def balanced(rng,lo,hi):
        return rng.permuted(np.tile([lo,lo,hi,hi],(256,1)),axis=1)
    base = balanced(rates,.4,.8),balanced(jumps,.15,.85)
    order = tie.permuted(np.tile(np.arange(3),(256,1)),axis=1)
    u,v = change.random((256,4,256)),jump.random((256,4,256))
    x,z = dr.uniform(-1,1,(256,4)),dp.uniform(-1,1,(256,4))
    for a,c in amps:
        r,p = base[0]+a*x,base[1]+c*z
        d = (u<r[:,:,None])*(1+(v<p[:,:,None]))
        f = np.stack([(d==k).mean(2) for k in range(3)],axis=-1)
        yield a,c,combine(r,p),f,order


def evaluate(*freq):
    stack = np.stack(freq)
    assert np.allclose(stack.sum(-1),1) and stack.min()>=-1e-14
    return evolve(matrix(stack))[:,:,0,0].T


def trial():
    elapsed = 0
    for b in range(16):
        for a,_,truth,f,order in worlds(443,b,[(x,x) for x in (0,.03,.06,.12)]):
            start = perf_counter()
            fit = combine(*factors(f,order))
            half = (fit+f)/2
            elapsed += perf_counter()-start
            limit = combine(*factors(truth,order))
            if not a:
                assert np.allclose(limit,truth)
            for i,row in enumerate(evaluate(truth,f,fit,half,limit)):
                yield b,i,a,*row
    print('grouping and averaging seconds',elapsed)


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path amplitude truth rows separate half limit'.split())
        out.writerows(trial())
