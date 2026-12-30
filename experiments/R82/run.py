from pathlib import Path
from time import perf_counter
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R79.run import np,validate,RATIOS,MIXED,reference,Evaluator,label,crossfit


def permute(ids,rng):
    shuffled = ids.copy()
    for parity in (0,1):
        group = ids[parity::2]
        index = np.argsort(group//3)
        for block in np.split(index,np.flatnonzero(np.diff(group[index]//3))+1):
            shuffled[parity+2*block] = rng.permutation(group[block])
        np.testing.assert_array_equal(np.sort(group),np.sort(shuffled[parity::2]))
    np.testing.assert_array_equal(ids//3,shuffled//3)
    return shuffled


def select(first,ratios=RATIOS):
    rows = []
    keys = np.arange(195).reshape(65,3)
    for seed in range(first,first+32):
        rng = np.random.default_rng(seed)
        paths = np.random.default_rng([seed,82])
        for r in ratios:
            start = perf_counter()
            pred,lead,p,order,t = validate(rng,64*r,return_predictions=True)
            y,ids = label(paths,p,order,keys)
            scores = np.stack([np.where(lead[a]>=q,pred[a],pred[b]) for a,b,q in MIXED])
            split = perf_counter()
            shuffled = permute(ids,np.random.default_rng([seed,82,r]))
            end = perf_counter()
            for name,key in [('aligned',ids),('permuted',shuffled),('deleted',ids//3)]:
                clock = perf_counter()
                z,missing = crossfit(key,y)
                if name=='aligned':
                    base = missing
                if name=='permuted':
                    assert missing==base
                mse = ((scores-z)**2).mean(1)
                idx = mse.argmin()
                rows.append((seed,r,name,*MIXED[idx],missing,np.mean((z-t)**2),mse[idx],
                             split-start,end-split,perf_counter()-clock))
    return rows
def execute(filename,first=8200):
    locked = select(first)
    data = reference(18)
    ev = {r:Evaluator(18,324*r,data) for r in RATIOS}
    memo = {}
    with open(filename,'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed ratio arm early late threshold missing label_error score shared_s permute_s fit_s target transitions audit_s'.split())
        for row in locked:
            r,opt = row[1],row[3:6]
            start = perf_counter()
            if (r,opt) not in memo:
                memo[r,opt] = ev[r].assess(opt)
            out.writerow([*row,*memo[r,opt],perf_counter()-start])


if __name__=="__main__":
    execute(sys.argv[1])
