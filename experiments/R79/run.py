from pathlib import Path
from time import perf_counter
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R78.run import np,validate,RATIOS,FIXED,MIXED,reference,Evaluator,lookup,fractions,label


def crossfit(keys,y):
    estimate = np.empty(len(y))
    missing = np.empty(len(y),bool)
    for parity in (0,1):
        test = np.arange(len(y))%2==parity
        n = np.bincount(keys[~test],minlength=195)
        hits = np.bincount(keys[~test],weights=y[~test],minlength=195)
        means = np.divide(hits,n,out=np.full(195,y[~test].mean()),where=n>0)
        estimate[test] = means[keys[test]]
        missing[test] = n[keys[test]]==0
    return estimate,missing.mean()


def select():
    keys = np.arange(195).reshape(65,3)
    start = perf_counter()
    tab = fractions(lookup(8),8)
    setup = perf_counter()-start
    rows = []
    for seed in range(7900,7964):
        rng = np.random.default_rng(seed)
        paths = np.random.default_rng([seed,79])
        for r in RATIOS:
            start = perf_counter()
            pred,lead,p,order,t = validate(rng,64*r,return_predictions=True)
            split = perf_counter()
            y,ids = label(paths,p,order,keys)
            before = perf_counter()
            empirical,missing = crossfit(ids,y)
            after = perf_counter()
            z = tab.ravel()[ids]
            assert np.isfinite(z).all()
            for name,opts in [('fixed',FIXED),('mixed',MIXED)]:
                clock = perf_counter()
                scores = np.stack([np.where(lead[a]>=q,pred[a],pred[b]) for a,b,q in opts])
                for k,target in [('binary',y),("conditional",z),("empirical",empirical)]:
                    mse = ((scores-target)**2).mean(1)
                    j = mse.argmin()
                    rows.append((seed,r,name,k,opts[j],mse[j],np.mean((target-t)**2),
                                 missing,after-before,setup,split-start,before-split,perf_counter()-clock))
                    clock = perf_counter()
    return rows


if __name__=='__main__':
    locked = select()
    data = reference(18)
    ev = {r:Evaluator(18,324*r,data) for r in RATIOS}
    memo = {}
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed ratio family label early late threshold score label_error missing crossfit_s setup_s source_s path_s fit_s target transitions audit_s'.split())
        for seed,r,name,k,opt,*stats in locked:
            start = perf_counter()
            if (r,opt) not in memo:
                memo[r,opt] = ev[r].assess(opt)
            out.writerow([seed,r,name,k,*opt,*stats,*memo[r,opt],perf_counter()-start])
