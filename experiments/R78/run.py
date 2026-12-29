from pathlib import Path
from time import perf_counter
import csv
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R77.run import np,validate,RATIOS,FIXED,MIXED,reference,Evaluator


def lookup(L):
    result = {}
    for orientation in (0,1):
        paths = {(0,False,False):1}
        for step in range(L*L//2):
            nxt = defaultdict(int)
            for (j,mixed,hit),w in paths.items():
                pos = 2*(j-step)
                for pair in (0,1,2):
                    first = 1 if pair==2 or (pair==1 and orientation==0) else -1
                    reached = hit or pos+max(first,2*pair-2)>=L-1
                    nxt[j+pair,mixed or pair==1,reached] += w*(2 if pair==1 else 1)
            paths = nxt
        for (j,mixed,hit),w in paths.items():
            if not mixed and orientation==1:
                continue
            key = j,orientation if mixed else 2
            result.setdefault(key,[0,0])[int(hit)] += w
    return result


def fractions(counts,L):
    tab = np.full((L*L+1,3),np.nan)
    for key,(miss,hit) in counts.items():
        tab[key] = hit/(miss+hit)
    return tab


def label(rng,p,order,tab,L=8):
    pairs = rng.binomial(2,p[:,None],size=(len(p),L*L//2))
    up = (pairs==2)|((pairs==1)&(order[:,None]==0))
    steps = np.stack((up,pairs-up),axis=2).reshape(len(p),-1)
    actual = ((2*steps-1).cumsum(1)>=L-1).any(1)
    # From here on access only measured steps.
    mixed = steps[:,::2]!=steps[:,1::2]
    first = mixed.argmax(1)
    obs = np.where(mixed.any(1),1-steps[np.arange(len(p)),2*first],2)
    conditional = tab[steps.sum(1),obs]
    assert np.isfinite(conditional).all()
    return actual,conditional


def select():
    start = perf_counter()
    tab = fractions(lookup(8),8)
    setup = perf_counter()-start
    rows = []
    for seed in range(7800,7832):
        rng = np.random.default_rng(seed)
        paths = np.random.default_rng([seed,78])
        for r in RATIOS:
            start = perf_counter()
            pred,lead,p,order,t = validate(rng,64*r,return_predictions=True)
            split = perf_counter()
            y,z = label(paths,p,order,tab)
            end = perf_counter()
            for name,opts in [('fixed',FIXED),('mixed',MIXED)]:
                clock = perf_counter()
                scores = np.stack([np.where(lead[a]>=q,pred[a],pred[b]) for a,b,q in opts])
                for k,target in [('binary',y),('conditional',z)]:
                    mse = ((scores-target)**2).mean(1)
                    j = mse.argmin()
                    rows.append((seed,r,name,k,opts[j],mse[j],np.mean((target-t)**2),
                                 setup,split-start,end-split,perf_counter()-clock))
                    clock = perf_counter()
    return rows


if __name__=='__main__':
    locked = select()
    data = reference(18)
    ev = {r:Evaluator(18,324*r,data) for r in RATIOS}
    memo = {}
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed ratio family label early late threshold score label_error setup_s source_s path_s fit_s target transitions audit_s'.split())
        for seed,r,name,k,opt,*stats in locked:
            start = perf_counter()
            if (r,opt) not in memo:
                memo[r,opt] = ev[r].assess(opt)
            out.writerow([seed,r,name,k,*opt,*stats,*memo[r,opt],perf_counter()-start])
