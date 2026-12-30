import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R76.run import validate,world,np,RATIOS,FIXED,MIXED,Evaluator,reference


def realized(rng,p,order):
    pairs = rng.binomial(2,p[:,None],size=(len(p),32))
    pos = np.cumsum(2*pairs-2,axis=1)
    # At odd times a mixed up-first pair is one above its final position.
    last_up = (pairs==2)|((pairs==1)&(order[:,None]==1))
    odd = pos+1-2*last_up
    return ((pos>=7)|(odd>=7)).any(1)


def select():
    choices = []
    for seed in range(7700,7732):
        rng = np.random.default_rng(seed)
        path_rng = np.random.default_rng([seed,77])
        for r in RATIOS:
            B = 64*r
            start = perf_counter()
            pred,lead,p,order,truth = validate(rng,B,return_predictions=True)
            generation = perf_counter()-start
            start = perf_counter()
            outcome = realized(path_rng,p,order)
            path_time = perf_counter()-start
            for name,opts in [('fixed',FIXED),('mixed',MIXED)]:
                start = perf_counter()
                forecasts = np.stack([np.where(lead[a]>=q,pred[a],pred[b]) for a,b,q in opts])
                exact = ((forecasts-truth)**2).mean(1)
                binary = ((forecasts-outcome)**2).mean(1)
                elapsed = perf_counter()-start
                for label,idx in [('exact',exact.argmin()),('binary',binary.argmin())]:
                    choices.append((seed,r,name,label,opts[idx],exact[idx],binary[idx],
                                    generation,path_time,elapsed))
    return choices


if __name__=='__main__':
    locked = select()
    data = reference(18)
    ev = {r:Evaluator(18,324*r,data) for r in RATIOS}
    memo = {}
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed ratio family label early late threshold exact_score binary_score source_s path_s search_s reads path_steps risk transitions audit_s'.split())
        for seed,r,name,label,opt,*stats in locked:
            start = perf_counter()
            if (r,opt) not in memo:
                memo[r,opt] = ev[r].assess(opt)
            out.writerow([seed,r,name,label,*opt,*stats,4096*(64*r+32),4096*64,
                          *memo[r,opt],perf_counter()-start])
