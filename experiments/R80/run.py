from pathlib import Path
from time import perf_counter
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R79.run import np,validate,RATIOS,MIXED,reference,Evaluator,label,crossfit


def partitions(ids):
    j,order = divmod(ids,3)
    for width in (1,2,4,8):
        yield width,0,j//width
        yield width,1,3*(j//width)+order


def select(first=8000):
    rows = []
    keys = np.arange(195).reshape(65,3)
    for seed in range(first,first+32):
        rng = np.random.default_rng(seed)
        paths = np.random.default_rng([seed,80])
        for r in RATIOS:
            start = perf_counter()
            pred,lead,p,order,t = validate(rng,64*r,return_predictions=True)
            y,ids = label(paths,p,order,keys)
            scores = np.stack([np.where(lead[a]>=q,pred[a],pred[b]) for a,b,q in MIXED])
            split = perf_counter()
            candidates = []
            for w,o,key in partitions(ids):
                z,missing = crossfit(key,y)
                candidates.append((np.mean((z-y)**2),w,o,z,missing))
            winner = int(np.argmin([x[0] for x in candidates]))
            end = perf_counter()
            candidates.append((0.,0,0,y.astype(float),0.))
            for i,(loss,w,o,z,missing) in enumerate(candidates):
                clock = perf_counter()
                mse = ((scores-z)**2).mean(1)
                idx = mse.argmin()
                rows.append((seed,r,w,o,int(i==winner),*MIXED[idx],loss,missing,
                             np.mean((z-t)**2),mse[idx],split-start,end-split,perf_counter()-clock))
    return rows


def execute(filename,first=8000):
    locked = select(first)
    data = reference(18)
    ev = {r:Evaluator(18,324*r,data) for r in RATIOS}
    memo = {}
    with open(filename,'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed ratio width keep chosen early late threshold loss missing label_error score shared_s search_s fit_s target transitions audit_s'.split())
        for row in locked:
            r,opt = row[1],row[5:8]
            start = perf_counter()
            if (r,opt) not in memo:
                memo[r,opt] = ev[r].assess(opt)
            out.writerow([*row,*memo[r,opt],perf_counter()-start])


if __name__=="__main__":
    execute(sys.argv[1])
