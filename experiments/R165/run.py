import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R164.run import np,source,batch,score,targets,hit,DESIGNS


def fit(seed,rho):
    x,y = source(seed,0,4096,rho)
    xt = x.transpose(0,2,1)
    w = np.linalg.solve(xt@x+.01*np.eye(x.shape[-1]),xt@y[:,None])
    return w,score(*source(seed,1,2048,rho),w)


def trial():
    clock = perf_counter()
    tables = {p:targets(p) for p in (.45,.75)}
    ref = perf_counter()-clock
    for seed in range(16500,16532):
        clock = perf_counter()
        weights,val = zip(*(fit(seed,p) for p in (.3,.9)))
        val = np.stack(val)
        common = val.mean(0).argmin()
        choices = val.argmin(1)
        search = perf_counter()-clock
        for j,(p,table) in enumerate(tables.items()):
            clock = perf_counter()
            x,y = batch(seed,32,2,4096,p,table)
            alpha = (p-.3)/.6
            a,b = [np.clip((x@w).squeeze(-1),0,1) for w in weights]
            loss = np.mean(((1-alpha)*a+alpha*b-y)**2,axis=1)
            audit = perf_counter()-clock
            for i,(views,d) in enumerate(DESIGNS):
                yield [seed,p,views,d,*val[:,i],int(i==common),int(i==choices[j]),int(i==choices[1-j]),loss[i],search,audit,ref]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('seed rho views spacing low high common nearest opposite mse search_s audit_s ref_s'.split())
        w.writerows(trial())
