import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R90.run import law,estimate,np
from R85.run import curve,lock,reference
from R84.run import Common,Evaluator


def weights(L,policies):
    data = reference(L)
    result = []
    for r,opt in policies.items():
        args = L,L*L*r,data
        one = (1,1,0)
        np.testing.assert_allclose(Common(*args,True).assess(one),
                                   Evaluator(*args).assess(one),rtol=0,atol=1e-12)
        result.append(curve(r,opt,data,L)[-1])
    return result


def choose(options,w):
    feasible = [(n*(b-1),64*n,b,n) for (b,n),(v,f) in options.items() if v*f*w<1e-6]
    return min(feasible)[2:] if feasible else None


def trial():
    start = perf_counter()
    policies = lock()
    source = weights(8,policies)
    mid = perf_counter()
    options = {}
    for b in (2,4,8,16,32):
        dist = law(b,32//b)
        for n in range(1,17):
            options[b,n] = estimate(dist,n,.001),np.exp(.001*n/4)
    chosen = choose(options,np.mean(source))
    end = perf_counter()
    target = weights(24,policies)
    oracle = choose(options,np.mean(target))
    elapsed = perf_counter()-end
    for (b,n),(v,f) in options.items():
        yield [b,n,(b-1)*n,64*n,v,f,int((b,n)==chosen),int((b,n)==oracle),
               v*np.mean(source),v*np.mean(target),mid-start,end-mid,elapsed,*source,*target]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('blocks episodes resets transitions variance factor selected oracle source target setup_s search_s audit_s'.split()
                     +[f'{name}{r}' for name in ['source','target'] for r in (1,2,3,4,6,8)])
        out.writerows(trial())
