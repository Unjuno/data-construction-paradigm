from pathlib import Path
from time import perf_counter
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R140.run import learn
from R137.run import np,sample,SIZES,hits,references,fit,predict


def bank(seed,L,masks):
    x,_,(p,k,o,mode) = sample(seed,L)
    bits = masks[:,x]
    freq = bits.mean(2)
    overlap = (bits[0]*bits[1:]).mean(2)
    y = hits(np.random.default_rng([seed,137,L]),L,p,o,mode) if L in SIZES else references(L)[k+4,(o<0).astype(int),mode]
    return np.column_stack([np.ones(len(o)),np.full(len(o),1/L),o/L]),freq.T,overlap.T,y


def design(base,f,h,j,full):
    u,v = f[:,0],f[:,j+1]
    w = h[:,j] if full else np.zeros_like(u)
    return np.column_stack([base*x[:,None] for x in (np.ones_like(u),u,v,u*u,u*v,v*v,w,w*w,u*w,v*w)])


def lock(seed):
    start = perf_counter()
    rows = list(learn(seed,n=128))[:4]
    masks = np.stack([rows[0][2]]+[r[3] for r in rows])
    mid = perf_counter()
    base,f,h,y = [np.concatenate(x) for x in zip(*(bank(seed,L,masks) for L in SIZES))]
    shared = perf_counter()-mid
    for j,row in enumerate(rows):
        for full in (0,1):
            clock = perf_counter()
            model = fit(design(base,f,h,j,full),y)
            yield seed,row[1],j,full,masks,model,mid-start,shared,perf_counter()-clock


if __name__=='__main__':
    locked = [r for s in range(14300,14332) for r in lock(s)]
    with open(sys.argv[1],'x') as file:
        out = csv.writer(file,lineterminator='\n')
        out.writerow('seed arm full mse mae bias discovery_s train_s fit_s test_s pred_s T D'.split())
        for seed,arm,j,full,masks,model,disc,shared,cost in locked:
            if j==0 and full==0:
                clock = perf_counter()
                base,f,h,y = bank(seed,32,masks)
                sample_s = perf_counter()-clock
            start = perf_counter()
            err = predict(model,design(base,f,h,j,full))-y
            out.writerow([seed,arm,full,np.mean(err**2),np.abs(err).mean(),err.mean(),disc,shared,cost,
                          sample_s,perf_counter()-start,*[''.join(map(str,m)) for m in masks[[0,j+1]]]])
