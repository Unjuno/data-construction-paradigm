import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R179.run import (np,targets,fit_endpoint,batch,SPACINGS,moments,orders,
                      corrected,evaluate)


def choose(features,signatures):
    return np.linalg.norm(signatures-features.mean(0),axis=1).argmin()


def trial():
    start = perf_counter()
    tables = {p:targets(p) for p in (.45,.75)}
    ref = perf_counter()-start
    for seed in range(18000,18032):
        start = perf_counter()
        (a,left),(b,right) = [fit_endpoint(seed,p) for p in (.3,.9)]
        params = [(l[0],r[0],(r[1]-l[1])/(r[0]-l[0])) for l,r in zip(left,right)]
        signatures = (left+right)/2
        setup = perf_counter()-start
        start = perf_counter()
        rows = [batch(seed,32,j,4096,p,tables[p]) for j,p in [(172,.45),(173,.75)]]
        xx = np.concatenate([r[0] for r in rows],axis=1)
        y,m = [np.concatenate([r[k] for r in rows]) for k in (1,2)]
        for x,d in zip(xx,SPACINGS):
            features = moments(x)
            clock = perf_counter()
            j = choose(features,signatures)
            routing = perf_counter()-clock
            for i,par in enumerate(params):
                low,high = [np.clip(x@w[i],0,1) for w in (a,b)]
                data = np.column_stack([features,low-y,high-low,m])
                for rate,row in orders(seed,data):
                    if rate not in (-1,.25):
                        continue
                    assert j==choose(row[:,:2],signatures)
                    result = evaluate(row,par,64)
                    raw,noise = corrected(row,par,64)
                    risk = result[5 if abs(raw-noise)>.0005 else 4]
                    yield [seed,d,SPACINGS[j],SPACINGS[i],rate,risk,setup,routing,perf_counter()-start,ref]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed spacing chosen candidate flip mse setup_s route_s cumulative_s ref_s'.split())
        out.writerows(trial())
